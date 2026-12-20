"""Unified Phase 1-8 pipeline for Fitness-7 Shoulders (Overhead Press) & Abs (Side Bends)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pose_estimation import PoseDetectionResult, PoseEstimator
from training.abs_utils import (
    ABS_SEQ_FEATURE_NAMES,
    ABS_SEQUENCE_LENGTH,
    ABS_TABULAR_FEATURE_NAMES,
    DEFAULT_ABS_MIN_VISIBILITY,
    extract_abs_tabular_features,
    extract_frame_abs_features,
    resample_abs_sequence,
)
from training.shoulder_utils import (
    DEFAULT_SHOULDER_MIN_VISIBILITY,
    SHOULDER_SEQ_FEATURE_NAMES,
    SHOULDER_SEQUENCE_LENGTH,
    SHOULDER_TABULAR_FEATURE_NAMES,
    extract_frame_shoulder_features,
    extract_shoulder_tabular_features,
    resample_shoulder_sequence,
)


DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "Fitness7"
DEFAULT_POSE_MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
PARTICIPANT_PATTERN = re.compile(r"(subject_\d+)", re.IGNORECASE)


class ExerciseGRUClassifier(nn.Module):
    """Compact PyTorch GRU temporal classifier shared for Shoulders and Abs."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_step = out[:, -1, :]
        mean_pool = torch.mean(out, dim=1)
        combined = self.norm(torch.cat([last_step, mean_pool], dim=-1))
        return self.head(combined)


@dataclass(frozen=True)
class ExerciseSpec:
    key: str
    raw_dir_name: str
    display_name: str
    processed_subdir: str
    reports_subdir: str
    model_prefix: str
    viewpoint: str
    movement_desc: str
    min_visibility: float
    sequence_length: int
    seq_feature_names: Tuple[str, ...]
    tab_feature_names: Tuple[str, ...]
    frame_extractor: Callable[[PoseDetectionResult, float], Optional[Any]]
    resampler: Callable[[np.ndarray, int], np.ndarray]
    tabular_extractor: Callable[[np.ndarray, float], np.ndarray]
    cycle_segmenter: Callable[[np.ndarray, np.ndarray, np.ndarray], List[Tuple[int, int, np.ndarray, float]]]


def _interpolate_short_gaps(features: np.ndarray, valid_mask: np.ndarray, max_gap: int = 2) -> np.ndarray:
    out = features.copy()
    n = len(valid_mask)
    if n == 0 or not np.any(valid_mask):
        return out
    idx = 0
    while idx < n:
        if valid_mask[idx]:
            idx += 1
            continue
        start = idx
        while idx < n and not valid_mask[idx]:
            idx += 1
        end = idx
        gap_len = end - start
        if start > 0 and end < n and gap_len <= max_gap:
            left_vec, right_vec = out[start - 1], out[end]
            for offset in range(gap_len):
                alpha = float(offset + 1) / float(gap_len + 1)
                out[start + offset] = (1.0 - alpha) * left_vec + alpha * right_vec
    return out


def _segment_valley_to_peak_to_valley(
    features: np.ndarray,
    valid_mask: np.ndarray,
    timestamps_ms: np.ndarray,
    signal_col: int,
    anchor_max_val: float,
    min_peak_val: float,
    min_rom: float,
    min_cycle_frames: int = 5,
    max_cycle_frames: int = 90,
    min_coverage: float = 0.75,
    max_median_torso_inc: Optional[float] = 40.0,
    torso_col: Optional[int] = None,
) -> List[Tuple[int, int, np.ndarray, float]]:
    """Segment low-anchor -> high-peak -> low-anchor repetition cycles."""
    n = len(valid_mask)
    if n < min_cycle_frames or np.sum(valid_mask) < min_cycle_frames:
        return []

    filled = _interpolate_short_gaps(features, valid_mask, max_gap=2)
    sig = filled[:, signal_col].astype(np.float64)
    if np.sum(np.isfinite(sig)) < min_cycle_frames:
        return []

    smoothed = sig.copy()
    for i in range(1, n - 1):
        w = sig[i - 1 : i + 2]
        if np.all(np.isfinite(w)):
            smoothed[i] = float(np.mean(w))

    anchors: List[int] = []
    i = 0
    while i < n:
        if not np.isfinite(smoothed[i]) or smoothed[i] > anchor_max_val:
            i += 1
            continue
        p_start = i
        while i < n and np.isfinite(smoothed[i]) and smoothed[i] <= anchor_max_val:
            i += 1
        anchors.append((p_start + i - 1) // 2)

    cycles: List[Tuple[int, int, np.ndarray, float]] = []
    a_idx = 0
    while a_idx < len(anchors) - 1:
        s = anchors[a_idx]
        while s + 1 < n and np.isfinite(smoothed[s + 1]) and smoothed[s + 1] <= anchor_max_val:
            s += 1
        s = max(0, s - 1)

        matched = False
        for b_idx in range(a_idx + 1, len(anchors)):
            e = anchors[b_idx]
            while e - 1 > s and np.isfinite(smoothed[e - 1]) and smoothed[e - 1] <= anchor_max_val:
                e -= 1
            e = min(n - 1, e + 1)

            length = e - s + 1
            if length < min_cycle_frames:
                continue
            if length > max_cycle_frames:
                break

            seg_valid = valid_mask[s : e + 1]
            if float(np.mean(seg_valid)) < min_coverage:
                continue

            seg_sig = smoothed[s : e + 1]
            if not np.all(np.isfinite(seg_sig[seg_valid])):
                continue

            peak_val = float(np.max(seg_sig[seg_valid]))
            start_val = float(seg_sig[0]) if np.isfinite(seg_sig[0]) else float(seg_sig[seg_valid][0])
            end_val = float(seg_sig[-1]) if np.isfinite(seg_sig[-1]) else float(seg_sig[seg_valid][-1])

            if (peak_val - start_val) >= min_rom and (peak_val - end_val) >= min_rom and peak_val >= min_peak_val:
                valid_feats = features[s : e + 1][seg_valid]
                if len(valid_feats) < min_cycle_frames:
                    continue
                if torso_col is not None and max_median_torso_inc is not None:
                    if float(np.median(valid_feats[:, torso_col])) > max_median_torso_inc:
                        continue
                duration_sec = max(float(timestamps_ms[e] - timestamps_ms[s]) / 1000.0, float(length) / 7.5)
                cycles.append((s, e, valid_feats, duration_sec))
                a_idx = b_idx
                matched = True
                break

        if not matched:
            a_idx += 1

    return cycles


def _segment_shoulder_cycles(features: np.ndarray, valid_mask: np.ndarray, timestamps_ms: np.ndarray) -> List[Tuple[int, int, np.ndarray, float]]:
    return _segment_valley_to_peak_to_valley(
        features,
        valid_mask,
        timestamps_ms,
        signal_col=6,  # mean_shoulder_abduction
        anchor_max_val=112.0,
        min_peak_val=132.0,
        min_rom=22.0,
        torso_col=14,
        max_median_torso_inc=38.0,
    )


def _segment_abs_cycles(features: np.ndarray, valid_mask: np.ndarray, timestamps_ms: np.ndarray) -> List[Tuple[int, int, np.ndarray, float]]:
    return _segment_valley_to_peak_to_valley(
        features,
        valid_mask,
        timestamps_ms,
        signal_col=0,  # abs_torso_inclination
        anchor_max_val=9.5,
        min_peak_val=11.5,
        min_rom=5.0,
        torso_col=0,
        max_median_torso_inc=45.0,
    )


EXERCISE_SPECS: Dict[str, ExerciseSpec] = {
    "shoulder": ExerciseSpec(
        key="shoulder",
        raw_dir_name="shoulder",
        display_name="SHOULDERS",
        processed_subdir="Shoulder",
        reports_subdir="Shoulder",
        model_prefix="shoulder",
        viewpoint="front",
        movement_desc="Dumbbell Overhead Shoulder Press",
        min_visibility=DEFAULT_SHOULDER_MIN_VISIBILITY,
        sequence_length=SHOULDER_SEQUENCE_LENGTH,
        seq_feature_names=SHOULDER_SEQ_FEATURE_NAMES,
        tab_feature_names=SHOULDER_TABULAR_FEATURE_NAMES,
        frame_extractor=extract_frame_shoulder_features,
        resampler=resample_shoulder_sequence,
        tabular_extractor=extract_shoulder_tabular_features,
        cycle_segmenter=_segment_shoulder_cycles,
    ),
    "abs": ExerciseSpec(
        key="abs",
        raw_dir_name="abs",
        display_name="ABS",
        processed_subdir="Abs",
        reports_subdir="Abs",
        model_prefix="abs",
        viewpoint="front",
        movement_desc="Standing Lateral Side Bends (Oblique Crunches)",
        min_visibility=DEFAULT_ABS_MIN_VISIBILITY,
        sequence_length=ABS_SEQUENCE_LENGTH,
        seq_feature_names=ABS_SEQ_FEATURE_NAMES,
        tab_feature_names=ABS_TABULAR_FEATURE_NAMES,
        frame_extractor=extract_frame_abs_features,
        resampler=resample_abs_sequence,
        tabular_extractor=extract_abs_tabular_features,
        cycle_segmenter=_segment_abs_cycles,
    ),
}


def _compute_md5(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _probe_video(file_path: Path) -> tuple[bool, float, int, int, int]:
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        cap.release()
        return False, 0.0, 0, 0, 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None or frame.size == 0 or fc <= 0 or w <= 0 or h <= 0:
        return False, fps, w, h, fc
    return True, fps, w, h, fc


def inspect_exercise(spec: ExerciseSpec) -> dict:
    raw_dir = DEFAULT_DATASET_ROOT / "Dataset Exercise-wise" / spec.raw_dir_name
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Exercise folder not found: '{raw_dir}'.")

    processed_dir = PROJECT_ROOT / "data" / "processed" / spec.processed_subdir
    reports_dir = PROJECT_ROOT / "reports" / spec.reports_subdir
    manifest_path = processed_dir / "manifest.csv"

    video_files = sorted(p for p in raw_dir.rglob("*") if p.is_file())
    raw_entries = []
    md5_groups: Dict[str, List[int]] = defaultdict(list)

    for idx, video_file in enumerate(video_files):
        parts = video_file.relative_to(raw_dir).parts
        form_raw = parts[0].lower() if len(parts) >= 1 else "unknown"
        form_label = "CORRECT" if form_raw == "good" else ("INCORRECT" if form_raw == "bad" else "UNKNOWN")
        viewpoint = parts[1].lower() if len(parts) >= 2 else "unknown"
        match = PARTICIPANT_PATTERN.search(video_file.name)
        participant_id = match.group(1).lower() if match else "UNKNOWN"
        video_format = video_file.suffix.lower().lstrip(".") or "unknown"
        md5_hash = _compute_md5(video_file)
        readable, fps, w, h, fc = _probe_video(video_file)
        dur = (fc / fps) if (readable and fps > 0) else 0.0

        raw_entries.append(
            {
                "video_filename": video_file.name,
                "full_video_path": video_file.relative_to(PROJECT_ROOT).as_posix(),
                "participant_id": participant_id,
                "exercise": spec.raw_dir_name,
                "form_label": form_label,
                "camera_viewpoint": viewpoint,
                "video_format": video_format,
                "frame_rate": round(fps, 3),
                "resolution": f"{w}x{h}" if readable else "0x0",
                "width": w,
                "height": h,
                "frame_count": fc,
                "duration_sec": round(dur, 3),
                "md5": md5_hash,
                "readable": readable,
            }
        )
        md5_groups[md5_hash].append(idx)

    duplicate_conflicts, duplicate_same_label = [], []
    conflict_indices, excluded_dup_indices = set(), set()
    dup_notes: Dict[int, str] = {}

    for md5_hash, indices in md5_groups.items():
        if len(indices) <= 1:
            continue
        labels = {raw_entries[i]["form_label"] for i in indices}
        paths = [raw_entries[i]["full_video_path"] for i in indices]
        subjects = [raw_entries[i]["participant_id"] for i in indices]
        if len(labels) > 1:
            duplicate_conflicts.append({"md5": md5_hash, "labels": sorted(labels), "subjects": subjects, "paths": paths})
            for i in indices:
                conflict_indices.add(i)
                dup_notes[i] = f"Excluded conflicting MD5 ({', '.join(paths)})"
        else:
            duplicate_same_label.append({"md5": md5_hash, "label": next(iter(labels)), "subjects": subjects, "paths": paths})
            dup_notes[indices[0]] = f"Canonical kept; duplicate of {', '.join(paths[1:])}"
            for i in indices[1:]:
                excluded_dup_indices.add(i)
                dup_notes[i] = f"Excluded duplicate of {raw_entries[indices[0]]['full_video_path']}"

    records = []
    for idx, entry in enumerate(raw_entries):
        if not entry["readable"]:
            status = "CORRUPTED"
        elif entry["participant_id"] == "UNKNOWN" or entry["form_label"] == "UNKNOWN":
            status = "AMBIGUOUS_METADATA"
        elif idx in conflict_indices:
            status = "DUPLICATE_LABEL_CONFLICT"
        elif idx in excluded_dup_indices:
            status = "DUPLICATE_EXCLUDED"
        else:
            status = "VALID"
        row = {k: v for k, v in entry.items() if k != "readable"}
        row["validation_status"] = status
        row["duplicate_note"] = dup_notes.get(idx, "")
        records.append(row)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    valid_selected = [r for r in records if r["camera_viewpoint"] == spec.viewpoint and r["validation_status"] == "VALID"]
    summary = {
        "exercise": spec.display_name,
        "movement": spec.movement_desc,
        "total_videos": len(records),
        "good_form_videos": sum(1 for r in records if r["form_label"] == "CORRECT"),
        "bad_form_videos": sum(1 for r in records if r["form_label"] == "INCORRECT"),
        "participant_count": len({r["participant_id"] for r in records}),
        "camera_viewpoint_distribution": dict(sorted(Counter(r["camera_viewpoint"] for r in records).items())),
        "fps_distribution": {str(k): v for k, v in sorted(Counter(r["frame_rate"] for r in records).items())},
        "frame_count_stats": {
            "min": min(r["frame_count"] for r in records),
            "median": sorted(r["frame_count"] for r in records)[len(records) // 2],
            "max": max(r["frame_count"] for r in records),
        },
        "corrupted_video_count": sum(1 for r in records if r["validation_status"] == "CORRUPTED"),
        "validation_status_distribution": dict(sorted(Counter(r["validation_status"] for r in records).items())),
        "duplicate_label_conflicts": duplicate_conflicts,
        "selected_viewpoint": spec.viewpoint,
        "selected_clean_videos": {
            "total": len(valid_selected),
            "by_label": dict(sorted(Counter(r["form_label"] for r in valid_selected).items())),
            "unique_participants": len({r["participant_id"] for r in valid_selected}),
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "dataset_inspection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_lines = [
        f"# Fitness-7 {spec.display_name.title()} Dataset Inspection Report",
        "",
        f"- **Identified Movement**: {spec.movement_desc}",
        f"- **Total Videos**: `{summary['total_videos']}` (`{summary['good_form_videos']}` `CORRECT`, `{summary['bad_form_videos']}` `INCORRECT`)",
        f"- **Participants**: `{summary['participant_count']}`",
        f"- **Viewpoints**: `{summary['camera_viewpoint_distribution']}`",
        f"- **FPS**: `{summary['fps_distribution']}` | **Frames (min/med/max)**: `{summary['frame_count_stats']['min']} / {summary['frame_count_stats']['median']} / {summary['frame_count_stats']['max']}`",
        f"- **Corrupted**: `{summary['corrupted_video_count']}` | **Validation Breakdown**: `{summary['validation_status_distribution']}`",
        f"- **Selected Viewpoint**: `{spec.viewpoint}` (`{summary['selected_clean_videos']['total']}` clean videos, `{summary['selected_clean_videos']['by_label']}`, `{summary['selected_clean_videos']['unique_participants']}` unique participants)",
    ]
    (reports_dir / "dataset_inspection.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def _extract_video_features(
    spec: ExerciseSpec,
    video_path: Path,
    estimator: PoseEstimator,
    sample_stride: int,
    start_timestamp_ms: int,
) -> tuple[dict, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video '{video_path}'.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    if fps <= 0:
        fps = 15.0

    num_features = len(spec.seq_feature_names)
    frame_features: List[np.ndarray] = []
    valid_mask: List[bool] = []
    timestamps_ms: List[int] = []

    frame_idx = 0
    last_ts = start_timestamp_ms
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % sample_stride == 0:
                ts_ms = start_timestamp_ms + int(round((frame_idx / fps) * 1000.0))
                if ts_ms <= last_ts:
                    ts_ms = last_ts + 1
                last_ts = ts_ms

                pose_res = estimator.detect(frame, timestamp_ms=ts_ms)
                extracted = spec.frame_extractor(pose_res, spec.min_visibility)
                if extracted is not None:
                    frame_features.append(extracted.features)
                    valid_mask.append(True)
                else:
                    frame_features.append(np.full((num_features,), np.nan, dtype=np.float32))
                    valid_mask.append(False)
                timestamps_ms.append(ts_ms)
            frame_idx += 1
    finally:
        cap.release()

    payload = {
        "features": np.stack(frame_features, axis=0) if frame_features else np.zeros((0, num_features), dtype=np.float32),
        "valid_mask": np.array(valid_mask, dtype=bool),
        "timestamps_ms": np.array(timestamps_ms, dtype=np.int64),
        "effective_fps": np.array([fps / float(sample_stride)], dtype=np.float32),
    }
    return payload, last_ts + 5000


def _create_participant_splits(cycle_records: List[dict], seed: int = 42) -> dict:
    participants = sorted({r["participant_id"] for r in cycle_records})
    if len(participants) < 6:
        raise RuntimeError(f"Insufficient participants ({len(participants)}) for 3-way split.")

    groups = np.array([r["participant_id"] for r in cycle_records])
    y = np.array([1 if r["form_label"] == "CORRECT" else 0 for r in cycle_records])

    def _has_both(indices: np.ndarray) -> bool:
        vals = set(y[indices].tolist())
        return 0 in vals and 1 in vals

    best_split = None
    for offset in range(150):
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed + offset)
        tr_idx, tmp_idx = next(gss1.split(np.zeros(len(y)), y, groups))
        if not (_has_both(tr_idx) and _has_both(tmp_idx)):
            continue
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + offset)
        va_rel, te_rel = next(gss2.split(np.zeros(len(tmp_idx)), y[tmp_idx], groups[tmp_idx]))
        va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]
        if not (_has_both(va_idx) and _has_both(te_idx)):
            continue
        imbalance = abs(float(np.mean(y[va_idx])) - float(np.mean(y[tr_idx]))) + abs(
            float(np.mean(y[te_idx])) - float(np.mean(y[tr_idx]))
        )
        if best_split is None or imbalance < best_split[0]:
            best_split = (imbalance, tr_idx, va_idx, te_idx)

    if best_split is None:
        raise RuntimeError("Failed to find balanced participant-independent splits.")

    _, tr_idx, va_idx, te_idx = best_split
    split_map: Dict[str, str] = {}
    for sp, idxs in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
        for i in idxs:
            split_map[cycle_records[i]["participant_id"]] = sp

    summary: Dict[str, Any] = {"participant_to_split": split_map, "splits": {}}
    for sp, idxs in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
        subjs = sorted({cycle_records[i]["participant_id"] for i in idxs})
        vids = sorted({cycle_records[i]["full_video_path"] for i in idxs})
        counts = Counter(cycle_records[i]["form_label"] for i in idxs)
        summary["splits"][sp] = {
            "participants": subjs,
            "participant_count": len(subjs),
            "video_count": len(vids),
            "cycle_count": int(len(idxs)),
            "class_distribution": dict(sorted(counts.items())),
        }
    return summary


def preprocess_exercise(spec: ExerciseSpec, sample_stride: int = 2, force_reextract: bool = False) -> dict:
    processed_dir = PROJECT_ROOT / "data" / "processed" / spec.processed_subdir
    manifest_path = processed_dir / "manifest.csv"
    features_dir = processed_dir / "features"
    sequences_dir = processed_dir / "sequences"
    features_dir.mkdir(parents=True, exist_ok=True)
    sequences_dir.mkdir(parents=True, exist_ok=True)

    valid_videos = []
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (
                row["camera_viewpoint"] == spec.viewpoint
                and row["validation_status"] == "VALID"
                and row["form_label"] in ("CORRECT", "INCORRECT")
            ):
                valid_videos.append(row)

    estimator: Optional[PoseEstimator] = None
    next_ts = 1000
    seq_list: List[np.ndarray] = []
    tab_list: List[np.ndarray] = []
    labels: List[int] = []
    cycle_records: List[dict] = []
    excluded: List[dict] = []

    try:
        for row in valid_videos:
            video_rel = row["full_video_path"]
            stem = Path(video_rel).stem
            cache_path = features_dir / f"{stem}.npz"
            if cache_path.is_file() and not force_reextract:
                data = np.load(cache_path, allow_pickle=False)
                feats, valid_mask, ts_ms = data["features"], data["valid_mask"], data["timestamps_ms"]
            else:
                if estimator is None:
                    estimator = PoseEstimator(
                        model_path=DEFAULT_POSE_MODEL_PATH,
                        min_landmark_visibility=spec.min_visibility,
                    )
                payload, next_ts = _extract_video_features(spec, PROJECT_ROOT / video_rel, estimator, sample_stride, next_ts)
                np.savez_compressed(cache_path, **payload)
                feats, valid_mask, ts_ms = payload["features"], payload["valid_mask"], payload["timestamps_ms"]

            cycles = spec.cycle_segmenter(feats, valid_mask, ts_ms)
            if not cycles:
                excluded.append({"full_video_path": video_rel, "participant_id": row["participant_id"], "form_label": row["form_label"]})
                continue

            label_int = 1 if row["form_label"] == "CORRECT" else 0
            for c_idx, (sf, ef, valid_feats, dur) in enumerate(cycles):
                seq = spec.resampler(valid_feats, spec.sequence_length)
                tab = spec.tabular_extractor(seq, dur)
                if not (np.all(np.isfinite(seq)) and np.all(np.isfinite(tab))):
                    continue
                seq_list.append(seq)
                tab_list.append(tab)
                labels.append(label_int)
                cycle_records.append(
                    {
                        "cycle_id": f"{stem}__rep_{c_idx + 1:02d}",
                        "full_video_path": video_rel,
                        "participant_id": row["participant_id"],
                        "form_label": row["form_label"],
                        "label_int": label_int,
                        "start_frame": int(sf),
                        "end_frame": int(ef),
                        "duration_sec": round(dur, 3),
                        "weak_supervision": "Inherited from video-level Fitness-7 label",
                    }
                )
    finally:
        if estimator is not None:
            estimator.close()

    if not cycle_records:
        raise RuntimeError(f"Zero cycles segmented for {spec.display_name}.")

    splits_info = _create_participant_splits(cycle_records)
    part_to_split = splits_info["participant_to_split"]
    split_arr = np.array([part_to_split[r["participant_id"]] for r in cycle_records])
    for rec in cycle_records:
        rec["split"] = part_to_split[rec["participant_id"]]

    X_seq = np.stack(seq_list, axis=0).astype(np.float32)
    X_tab = np.stack(tab_list, axis=0).astype(np.float32)
    y_arr = np.array(labels, dtype=np.int64)

    np.savez_compressed(
        sequences_dir / f"{spec.model_prefix}_dataset.npz",
        X_seq=X_seq,
        X_tab=X_tab,
        y=y_arr,
        split=split_arr,
        participant_id=np.array([r["participant_id"] for r in cycle_records]),
        video_path=np.array([r["full_video_path"] for r in cycle_records]),
        cycle_id=np.array([r["cycle_id"] for r in cycle_records]),
        sequence_feature_names=np.array(spec.seq_feature_names),
        tabular_feature_names=np.array(spec.tab_feature_names),
    )

    with (sequences_dir / "cycles_index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cycle_records[0].keys()))
        writer.writeheader()
        writer.writerows(cycle_records)

    summary = {
        "exercise": spec.display_name,
        "total_clean_videos": len(valid_videos),
        "excluded_videos_count": len(excluded),
        "excluded_videos": excluded,
        "total_extracted_cycles": len(cycle_records),
        "sequence_shape": list(X_seq.shape),
        "tabular_shape": list(X_tab.shape),
        "sample_stride": sample_stride,
        "splits": splits_info["splits"],
        "participant_to_split": part_to_split,
        "weak_supervision_note": "Labels on extracted cycles are weak supervision inherited from video-level Fitness-7 labels.",
    }
    (processed_dir / "splits.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    prec, rec, f1_cls, sup = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision_macro": round(float(macro_prec), 4),
        "recall_macro": round(float(macro_rec), 4),
        "f1_macro": round(float(macro_f1), 4),
        "per_class": {
            "INCORRECT": {"precision": round(float(prec[0]), 4), "recall": round(float(rec[0]), 4), "f1": round(float(f1_cls[0]), 4), "support": int(sup[0])},
            "CORRECT": {"precision": round(float(prec[1]), 4), "recall": round(float(rec[1]), 4), "f1": round(float(f1_cls[1]), 4), "support": int(sup[1])},
        },
        "confusion_matrix": cm,
    }


def _train_rf_and_gru(spec: ExerciseSpec, splits_meta: dict) -> Dict[str, Any]:
    ds_path = PROJECT_ROOT / "data" / "processed" / spec.processed_subdir / "sequences" / f"{spec.model_prefix}_dataset.npz"
    data = np.load(ds_path, allow_pickle=False)
    X_tab = data["X_tab"].astype(np.float64)
    X_seq = data["X_seq"].astype(np.float32)
    y = data["y"].astype(np.int64)
    split = data["split"]
    participants = data["participant_id"]
    tab_names = [str(x) for x in data["tabular_feature_names"].tolist()]
    seq_names = [str(x) for x in data["sequence_feature_names"].tolist()]

    tr_mask, va_mask, te_mask = split == "train", split == "val", split == "test"
    X_tr_tab, y_tr, g_tr = X_tab[tr_mask], y[tr_mask], participants[tr_mask]
    X_va_tab, y_va = X_tab[va_mask], y[va_mask]
    X_te_tab, y_te = X_tab[te_mask], y[te_mask]

    # Random Forest CV
    t0 = time.perf_counter()
    cv = StratifiedGroupKFold(n_splits=min(4, len(set(g_tr.tolist()))))
    best_cv = (-1.0, -1.0)
    best_params: Dict[str, Any] = {}
    trials = 0
    for n_est, max_d, min_leaf, cw in product([100, 200], [3, 5, 7], [2, 3, 4], ["balanced", "balanced_subsample"]):
        trials += 1
        f1s, incs = [], []
        for tr_i, va_i in cv.split(X_tr_tab, y_tr, g_tr):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", RandomForestClassifier(n_estimators=n_est, max_depth=max_d, min_samples_leaf=min_leaf, max_features="sqrt", class_weight=cw, random_state=42, n_jobs=1)),
            ])
            pipe.fit(X_tr_tab[tr_i], y_tr[tr_i])
            m = compute_classification_metrics(y_tr[va_i], pipe.predict(X_tr_tab[va_i]))
            f1s.append(m["f1_macro"])
            incs.append(m["per_class"]["INCORRECT"]["recall"])
        sc = (float(np.mean(f1s)), float(np.mean(incs)))
        if sc > best_cv:
            best_cv = sc
            best_params = {"n_estimators": n_est, "max_depth": max_d, "min_samples_leaf": min_leaf, "max_features": "sqrt", "class_weight": cw, "random_state": 42}

    rf_pipe = Pipeline([("scaler", StandardScaler()), ("classifier", RandomForestClassifier(**best_params, n_jobs=1))])
    rf_pipe.fit(X_tr_tab, y_tr)
    rf_out = PROJECT_ROOT / "models" / f"{spec.model_prefix}_form_classifier.joblib"
    rf_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"exercise": spec.display_name, "model_type": "RandomForestClassifier", "pipeline": rf_pipe, "feature_names": tab_names, "class_labels": {0: "INCORRECT", 1: "CORRECT"}, "decision_threshold": 0.5, "best_params": best_params}, rf_out)
    rf_res = {
        "model_path": rf_out.relative_to(PROJECT_ROOT).as_posix(),
        "training_duration_sec": round(time.perf_counter() - t0, 3),
        "num_trials": trials,
        "best_params": best_params,
        "cv_macro_f1": round(best_cv[0], 4),
        "train": compute_classification_metrics(y_tr, rf_pipe.predict(X_tr_tab)),
        "val": compute_classification_metrics(y_va, rf_pipe.predict(X_va_tab)),
        "test": compute_classification_metrics(y_te, rf_pipe.predict(X_te_tab)),
    }

    # GRU training
    t1 = time.perf_counter()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cpu")
    X_tr_s, X_va_s, X_te_s = X_seq[tr_mask], X_seq[va_mask], X_seq[te_mask]
    seq_mean = np.mean(X_tr_s, axis=(0, 1), keepdims=True).astype(np.float32)
    seq_std = np.where(np.std(X_tr_s, axis=(0, 1), keepdims=True) < 1e-6, 1.0, np.std(X_tr_s, axis=(0, 1), keepdims=True)).astype(np.float32)

    X_tr_n = (X_tr_s - seq_mean) / seq_std
    X_va_n = (X_va_s - seq_mean) / seq_std
    X_te_n = (X_te_s - seq_mean) / seq_std

    counts = np.bincount(y_tr, minlength=2).astype(np.float32)
    weights = np.where(counts > 0, float(np.sum(counts)) / (2.0 * counts), 1.0).astype(np.float32)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    loader = DataLoader(TensorDataset(torch.tensor(X_tr_n), torch.tensor(y_tr)), batch_size=16, shuffle=True)
    X_va_t, y_va_t = torch.tensor(X_va_n), torch.tensor(y_va)

    model = ExerciseGRUClassifier(input_size=X_tr_n.shape[2], hidden_size=32, num_layers=2, dropout=0.3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best_f1, best_loss, best_epoch, best_state, no_imp = -1.0, float("inf"), 0, None, 0
    history = []

    for epoch in range(1, 121):
        model.train()
        rloss = 0.0
        for bx, by in loader:
            opt.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            rloss += float(loss.item()) * len(bx)
        tr_loss = rloss / float(len(X_tr_n))

        model.eval()
        with torch.no_grad():
            v_logits = model(X_va_t)
            v_loss = float(criterion(v_logits, y_va_t).item())
            v_pred = torch.argmax(v_logits, dim=-1).numpy()
        vm = compute_classification_metrics(y_va, v_pred)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 6), "val_loss": round(v_loss, 6), "val_macro_f1": vm["f1_macro"]})
        if (vm["f1_macro"] > best_f1 + 1e-4) or (abs(vm["f1_macro"] - best_f1) <= 1e-4 and v_loss < best_loss - 1e-4):
            best_f1, best_loss, best_epoch, no_imp = vm["f1_macro"], min(best_loss, v_loss), epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 25:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tr_p = torch.argmax(model(torch.tensor(X_tr_n)), dim=-1).numpy()
        va_p = torch.argmax(model(X_va_t), dim=-1).numpy()
        te_p = torch.argmax(model(torch.tensor(X_te_n)), dim=-1).numpy()

    gru_out = PROJECT_ROOT / "models" / f"{spec.model_prefix}_gru.pth"
    torch.save({
        "exercise": spec.display_name,
        "model_type": "ExerciseGRUClassifier",
        "state_dict": best_state,
        "model_config": {"input_size": int(X_tr_n.shape[2]), "hidden_size": 32, "num_layers": 2, "dropout": 0.3, "num_classes": 2},
        "sequence_length": int(X_tr_n.shape[1]),
        "feature_names": seq_names,
        "class_labels": {0: "INCORRECT", 1: "CORRECT"},
        "seq_mean": seq_mean,
        "seq_std": seq_std,
        "best_epoch": best_epoch,
    }, gru_out)
    gru_res = {
        "model_path": gru_out.relative_to(PROJECT_ROOT).as_posix(),
        "device_used": str(device),
        "training_duration_sec": round(time.perf_counter() - t1, 3),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "train": compute_classification_metrics(y_tr, tr_p),
        "val": compute_classification_metrics(y_va, va_p),
        "test": compute_classification_metrics(y_te, te_p),
        "history": history,
    }

    rf_val, gru_val = rf_res["val"], gru_res["val"]
    rf_score = (rf_val["f1_macro"], rf_val["per_class"]["INCORRECT"]["recall"], rf_val["accuracy"])
    gru_score = (gru_val["f1_macro"], gru_val["per_class"]["INCORRECT"]["recall"], gru_val["accuracy"])
    if gru_score > rf_score:
        selected_type, selected_path = "ExerciseGRUClassifier", gru_res["model_path"]
        reason = f"PyTorch GRU outperformed Random Forest on validation (macro F1 {gru_val['f1_macro']:.4f} vs {rf_val['f1_macro']:.4f})."
    else:
        selected_type, selected_path = "RandomForestClassifier", rf_res["model_path"]
        reason = f"Random Forest matched or outperformed PyTorch GRU on validation (macro F1 {rf_val['f1_macro']:.4f} vs {gru_val['f1_macro']:.4f})."

    scaler = rf_pipe.named_steps["scaler"]
    meta_out = PROJECT_ROOT / "models" / f"{spec.model_prefix}_metadata.json"
    meta_out.write_text(
        json.dumps(
            {
                "exercise_name": spec.display_name,
                "movement": spec.movement_desc,
                "selected_model_type": selected_type,
                "selected_model_path": selected_path,
                "selection_reason": reason,
                "available_models": {"RandomForestClassifier": rf_res["model_path"], "ExerciseGRUClassifier": gru_res["model_path"]},
                "class_labels": {"0": "INCORRECT", "1": "CORRECT"},
                "sequence_feature_names": seq_names,
                "tabular_feature_names": tab_names,
                "sequence_length": int(X_seq.shape[1]),
                "camera_viewpoint": spec.viewpoint,
                "training_date_utc": datetime.now(timezone.utc).isoformat(),
                "normalization_parameters": {
                    "rf_scaler_mean": scaler.mean_.tolist(),
                    "rf_scaler_scale": scaler.scale_.tolist(),
                    "gru_seq_mean": seq_mean.reshape(-1).tolist(),
                    "gru_seq_std": seq_std.reshape(-1).tolist(),
                },
                "training_participant_split": splits_meta["splits"],
                "evaluation_metrics": {"RandomForestClassifier": rf_res, "ExerciseGRUClassifier": {k: v for k, v in gru_res.items() if k != "history"}},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {"selected_model_type": selected_type, "selected_model_path": selected_path, "selection_reason": reason, "random_forest": rf_res, "gru": gru_res}
    _write_reports(PROJECT_ROOT / "reports" / spec.reports_subdir, spec, summary, splits_meta)
    return summary


def _write_reports(reports_dir: Path, spec: ExerciseSpec, summary: dict, splits_meta: dict) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    rf, gru = summary["random_forest"], summary["gru"]

    # Charts
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (title, m) in zip(axes, (("Random Forest (Test)", rf["test"]), ("PyTorch GRU (Test)", gru["test"]))):
        cm = np.array(m["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["INCORRECT", "CORRECT"])
        ax.set_yticklabels(["INCORRECT", "CORRECT"])
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="black", fontsize=12)
    plt.tight_layout()
    plt.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([h["epoch"] for h in gru["history"]], [h["train_loss"] for h in gru["history"]], label="Train Loss")
    ax.plot([h["epoch"] for h in gru["history"]], [h["val_loss"] for h in gru["history"]], label="Validation Loss")
    ax.axvline(gru["best_epoch"], color="green", linestyle="--", label=f"Best Epoch ({gru['best_epoch']})")
    ax.set_title(f"{spec.display_name.title()} GRU Loss Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "gru_loss_curve.png", dpi=150)
    plt.close(fig)

    # CSV
    with (reports_dir / "evaluation_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "split", "accuracy", "balanced_accuracy", "f1_macro", "incorrect_recall", "correct_recall"])
        for mname, mres in (("RandomForest", rf), ("PyTorchGRU", gru)):
            for sp in ("train", "val", "test"):
                sm = mres[sp]
                writer.writerow([mname, sp, sm["accuracy"], sm["balanced_accuracy"], sm["f1_macro"], sm["per_class"]["INCORRECT"]["recall"], sm["per_class"]["CORRECT"]["recall"]])

    eval_lines = [
        f"# {spec.display_name.title()} Posture Classification Evaluation Report",
        "",
        f"- **Movement**: {spec.movement_desc} (`{spec.viewpoint}` view)",
        f"- **Extracted Cycles**: `{splits_meta['total_extracted_cycles']}` across `{splits_meta['total_clean_videos']}` clean videos (`{splits_meta['excluded_videos_count']}` excluded)",
        f"- **Selected Model**: `{summary['selected_model_type']}` -> `{summary['selected_model_path']}`",
        "",
        "| Model | Split | Accuracy | Balanced Acc | Macro F1 | INCORRECT Recall | CORRECT Recall |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for mname, mres in (("Random Forest", rf), ("PyTorch GRU", gru)):
        for sp in ("val", "test"):
            sm = mres[sp]
            eval_lines.append(
                f"| {mname} | {sp} | {sm['accuracy']:.4f} | {sm['balanced_accuracy']:.4f} | {sm['f1_macro']:.4f} | "
                f"{sm['per_class']['INCORRECT']['recall']:.4f} | {sm['per_class']['CORRECT']['recall']:.4f} |"
            )
    eval_lines.extend([
        "",
        "## Test Confusion Matrices (`[[TN, FP], [FN, TP]]`)",
        f"- Random Forest: `{rf['test']['confusion_matrix']}`",
        f"- PyTorch GRU: `{gru['test']['confusion_matrix']}`",
    ])
    (reports_dir / "posture_evaluation.md").write_text("\n".join(eval_lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect, preprocess, and train Shoulders and Abs models.")
    parser.add_argument("--exercise", choices=["shoulder", "abs", "all"], default="all")
    parser.add_argument("--sample-stride", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    keys = ["shoulder", "abs"] if args.exercise == "all" else [args.exercise]
    results = {}
    for k in keys:
        spec = EXERCISE_SPECS[k]
        insp = inspect_exercise(spec)
        prep = preprocess_exercise(spec, sample_stride=args.sample_stride, force_reextract=args.force)
        train_res = _train_rf_and_gru(spec, prep)
        results[k] = {
            "clean_videos": insp["selected_clean_videos"],
            "cycles": prep["total_extracted_cycles"],
            "splits": {sp: prep["splits"][sp]["cycle_count"] for sp in ("train", "val", "test")},
            "selected": train_res["selected_model_path"],
            "rf_val_test": [train_res["random_forest"]["val"]["accuracy"], train_res["random_forest"]["test"]["accuracy"]],
            "gru_val_test": [train_res["gru"]["val"]["accuracy"], train_res["gru"]["test"]["accuracy"]],
        }
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
