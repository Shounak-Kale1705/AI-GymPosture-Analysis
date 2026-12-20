"""Phase 2 & 3: Preprocess Fitness-7 side-view squat videos and build participant splits."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pose_estimation import PoseEstimator
from training.inference_utils import (
    DEFAULT_MIN_VISIBILITY,
    SEQUENCE_FEATURE_NAMES,
    SEQUENCE_LENGTH,
    TABULAR_FEATURE_NAMES,
    extract_frame_squat_features,
    extract_tabular_features,
    resample_sequence,
)


DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "Squat" / "manifest.csv"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "Squat"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"


def _load_valid_side_videos(manifest_path: Path) -> List[dict]:
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found at '{manifest_path}'. Run training/inspect_dataset.py first."
        )
    rows: List[dict] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (
                row["camera_viewpoint"] == "side"
                and row["validation_status"] == "VALID"
                and row["form_label"] in ("CORRECT", "INCORRECT")
            ):
                rows.append(row)
    return rows


def _extract_video_features(
    video_path: Path,
    estimator: PoseEstimator,
    sample_stride: int,
    min_visibility: float,
    start_timestamp_ms: int,
) -> tuple[dict, int]:
    """Read a video chronologically and extract frame-level normalized squat features."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video '{video_path}'.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    if fps <= 0:
        fps = 15.0

    num_features = len(SEQUENCE_FEATURE_NAMES)
    frame_features: List[np.ndarray] = []
    valid_mask: List[bool] = []
    timestamps_ms: List[int] = []
    active_sides: List[str] = []

    frame_idx = 0
    preferred_side: Optional[str] = None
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
                extracted = extract_frame_squat_features(
                    pose_res,
                    min_visibility=min_visibility,
                    preferred_side=preferred_side,
                )
                if extracted is not None:
                    preferred_side = extracted.active_side
                    frame_features.append(extracted.features)
                    valid_mask.append(True)
                    timestamps_ms.append(ts_ms)
                    active_sides.append(extracted.active_side)
                else:
                    frame_features.append(np.full((num_features,), np.nan, dtype=np.float32))
                    valid_mask.append(False)
                    timestamps_ms.append(ts_ms)
                    active_sides.append("NONE")

            frame_idx += 1
    finally:
        cap.release()

    payload = {
        "features": np.stack(frame_features, axis=0)
        if frame_features
        else np.zeros((0, num_features), dtype=np.float32),
        "valid_mask": np.array(valid_mask, dtype=bool),
        "timestamps_ms": np.array(timestamps_ms, dtype=np.int64),
        "active_sides": np.array(active_sides),
        "effective_fps": np.array([fps / float(sample_stride)], dtype=np.float32),
    }
    return payload, last_ts + 5000


def _interpolate_short_gaps(features: np.ndarray, valid_mask: np.ndarray, max_gap: int = 3) -> np.ndarray:
    """Fill short missing-landmark gaps (<= max_gap) by linear interpolation without fabricating long gaps."""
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
            left_vec = out[start - 1]
            right_vec = out[end]
            for offset in range(gap_len):
                alpha = float(offset + 1) / float(gap_len + 1)
                out[start + offset] = (1.0 - alpha) * left_vec + alpha * right_vec
    return out


def _segment_squat_cycles(
    features: np.ndarray,
    valid_mask: np.ndarray,
    timestamps_ms: np.ndarray,
    min_cycle_frames: int = 8,
    max_cycle_frames: int = 120,
    min_rom_deg: float = 20.0,
    standing_threshold_deg: float = 148.0,
    min_coverage: float = 0.80,
) -> List[Tuple[int, int, np.ndarray, float]]:
    """Segment standing -> squat -> standing cycles using smoothed knee-angle extrema.

    Returns list of (start_idx, end_idx, valid_cycle_features, duration_sec).
    Cycles that lack a clear descent/ascent or sufficient landmark coverage are omitted.
    """
    n = len(valid_mask)
    if n < min_cycle_frames or np.sum(valid_mask) < min_cycle_frames:
        return []

    filled = _interpolate_short_gaps(features, valid_mask, max_gap=2)
    knee = filled[:, 0].astype(np.float64)
    finite_mask = np.isfinite(knee)
    if np.sum(finite_mask) < min_cycle_frames:
        return []

    # Smooth valid knee angles slightly (3-frame box filter) for peak detection only.
    smoothed_knee = knee.copy()
    for i in range(1, n - 1):
        window = knee[i - 1 : i + 2]
        if np.all(np.isfinite(window)):
            smoothed_knee[i] = float(np.mean(window))

    # Locate candidate standing anchor points (local maxima >= standing_threshold_deg).
    anchors: List[int] = []
    i = 0
    while i < n:
        if not np.isfinite(smoothed_knee[i]) or smoothed_knee[i] < standing_threshold_deg:
            i += 1
            continue
        # Find local peak within this standing plateau.
        plateau_start = i
        while i < n and np.isfinite(smoothed_knee[i]) and smoothed_knee[i] >= standing_threshold_deg:
            i += 1
        plateau_end = i  # exclusive
        if anchors:
            # End of previous plateau enters descent, start of next plateau exits ascent.
            pass
        anchors.append((plateau_start + plateau_end - 1) // 2)

    # Also allow start/end of video if user begins/ends standing near threshold.
    if not anchors and np.isfinite(smoothed_knee[0]) and smoothed_knee[0] >= 140.0:
        anchors.append(0)

    cycles: List[Tuple[int, int, np.ndarray, float]] = []
    # Walk pairs of standing anchors to find genuine squat cycles.
    a_idx = 0
    while a_idx < len(anchors) - 1:
        start_anchor = anchors[a_idx]
        # Advance start_anchor to the edge just before leaving standing.
        s = start_anchor
        while s + 1 < n and np.isfinite(smoothed_knee[s + 1]) and smoothed_knee[s + 1] >= standing_threshold_deg:
            s += 1
        s = max(0, s - 1)

        matched = False
        for b_idx in range(a_idx + 1, len(anchors)):
            end_anchor = anchors[b_idx]
            # Pull end_anchor back to when standing is regained.
            e = end_anchor
            while e - 1 > s and np.isfinite(smoothed_knee[e - 1]) and smoothed_knee[e - 1] >= standing_threshold_deg:
                e -= 1
            e = min(n - 1, e + 1)

            length = e - s + 1
            if length < min_cycle_frames:
                continue
            if length > max_cycle_frames:
                break

            seg_valid = valid_mask[s : e + 1]
            coverage = float(np.mean(seg_valid))
            if coverage < min_coverage:
                continue

            seg_knee = smoothed_knee[s : e + 1]
            if not np.all(np.isfinite(seg_knee[seg_valid])):
                continue

            min_knee = float(np.min(seg_knee[seg_valid]))
            start_knee = float(seg_knee[0]) if np.isfinite(seg_knee[0]) else float(seg_knee[seg_valid][0])
            end_knee = float(seg_knee[-1]) if np.isfinite(seg_knee[-1]) else float(seg_knee[seg_valid][-1])

            if (start_knee - min_knee) >= min_rom_deg and (end_knee - min_knee) >= min_rom_deg and min_knee <= 140.0:
                valid_feats = features[s : e + 1][seg_valid]
                # Reject cycles containing MediaPipe skeleton-inversion glitches
                # (shoulder below hip or ankle above hip in upright/squat pose).
                if (
                    len(valid_feats) >= min_cycle_frames
                    and float(np.max(valid_feats[:, 8])) <= 0.05
                    and float(np.min(valid_feats[:, 12])) >= 0.10
                ):
                    duration_sec = max(
                        float(timestamps_ms[e] - timestamps_ms[s]) / 1000.0,
                        float(length) / 15.0,
                    )
                    cycles.append((s, e, valid_feats, duration_sec))
                    a_idx = b_idx
                    matched = True
                    break

        if not matched:
            a_idx += 1

    return cycles


def _create_participant_splits(
    cycle_records: List[dict],
    seed: int = 42,
) -> dict:
    """Split participants into ~70% train / ~15% val / ~15% test with zero participant overlap."""
    participants = sorted({r["participant_id"] for r in cycle_records})
    if len(participants) < 6:
        raise RuntimeError(f"Insufficient participants ({len(participants)}) for 3-way split.")

    # Map each participant to their labels and cycle counts.
    subj_labels: Dict[str, set] = {}
    for rec in cycle_records:
        subj_labels.setdefault(rec["participant_id"], set()).add(rec["form_label"])

    groups = np.array([r["participant_id"] for r in cycle_records])
    y = np.array([1 if r["form_label"] == "CORRECT" else 0 for r in cycle_records])

    def _has_both_classes(indices: np.ndarray) -> bool:
        vals = set(y[indices].tolist())
        return 0 in vals and 1 in vals

    # Search seeds deterministically with GroupShuffleSplit so val & test both contain both classes
    # and match ~70 / ~15 / ~15 participant proportions.
    best_split = None
    for offset in range(100):
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed + offset)
        train_idx, temp_idx = next(gss1.split(np.zeros(len(y)), y, groups))
        if not (_has_both_classes(train_idx) and _has_both_classes(temp_idx)):
            continue

        temp_groups = groups[temp_idx]
        temp_y = y[temp_idx]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + offset)
        val_rel, test_rel = next(gss2.split(np.zeros(len(temp_y)), temp_y, temp_groups))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]
        if not (_has_both_classes(val_idx) and _has_both_classes(test_idx)):
            continue

        # Score balance across splits.
        val_pos = float(np.mean(y[val_idx]))
        test_pos = float(np.mean(y[test_idx]))
        train_pos = float(np.mean(y[train_idx]))
        imbalance = abs(val_pos - train_pos) + abs(test_pos - train_pos)
        if best_split is None or imbalance < best_split[0]:
            best_split = (imbalance, train_idx, val_idx, test_idx)

    if best_split is None:
        raise RuntimeError("Failed to find a balanced participant-independent train/val/test split.")

    _, train_idx, val_idx, test_idx = best_split
    split_map: Dict[str, str] = {}
    for idx in train_idx:
        split_map[cycle_records[idx]["participant_id"]] = "train"
    for idx in val_idx:
        split_map[cycle_records[idx]["participant_id"]] = "val"
    for idx in test_idx:
        split_map[cycle_records[idx]["participant_id"]] = "test"

    # Assert zero participant overlap and zero video overlap.
    train_p = {cycle_records[i]["participant_id"] for i in train_idx}
    val_p = {cycle_records[i]["participant_id"] for i in val_idx}
    test_p = {cycle_records[i]["participant_id"] for i in test_idx}
    assert train_p.isdisjoint(val_p) and train_p.isdisjoint(test_p) and val_p.isdisjoint(test_p)

    summary = {"participant_to_split": split_map, "splits": {}}
    for name, idxs in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        subjs = sorted({cycle_records[i]["participant_id"] for i in idxs})
        vids = sorted({cycle_records[i]["video_path"] for i in idxs})
        counts = Counter(cycle_records[i]["form_label"] for i in idxs)
        summary["splits"][name] = {
            "participants": subjs,
            "participant_count": len(subjs),
            "video_count": len(vids),
            "cycle_count": int(len(idxs)),
            "class_distribution": dict(sorted(counts.items())),
        }
    return summary


def preprocess_squat_dataset(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    sample_stride: int = 1,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
    force_reextract: bool = False,
) -> dict:
    """Extract landmarks, segment squat cycles, build sequences/tabular features, and split by participant."""
    valid_videos = _load_valid_side_videos(manifest_path)
    features_dir = processed_dir / "features"
    sequences_dir = processed_dir / "sequences"
    features_dir.mkdir(parents=True, exist_ok=True)
    sequences_dir.mkdir(parents=True, exist_ok=True)

    estimator: Optional[PoseEstimator] = None
    next_ts = 1000

    sequence_list: List[np.ndarray] = []
    tabular_list: List[np.ndarray] = []
    labels_list: List[int] = []
    cycle_records: List[dict] = []
    excluded_videos: List[dict] = []
    processed_videos_count = 0
    cached_videos_count = 0

    try:
        for row in valid_videos:
            video_rel = row["video_path"]
            video_abs = PROJECT_ROOT / video_rel
            stem = Path(video_rel).stem
            cache_path = features_dir / f"{stem}.npz"

            if cache_path.is_file() and not force_reextract:
                data = np.load(cache_path, allow_pickle=False)
                feats = data["features"]
                valid_mask = data["valid_mask"]
                timestamps_ms = data["timestamps_ms"]
                cached_videos_count += 1
            else:
                if estimator is None:
                    estimator = PoseEstimator(
                        model_path=model_path,
                        min_landmark_visibility=min_visibility,
                    )
                payload, next_ts = _extract_video_features(
                    video_abs,
                    estimator=estimator,
                    sample_stride=sample_stride,
                    min_visibility=min_visibility,
                    start_timestamp_ms=next_ts,
                )
                np.savez_compressed(cache_path, **payload)
                feats = payload["features"]
                valid_mask = payload["valid_mask"]
                timestamps_ms = payload["timestamps_ms"]
                processed_videos_count += 1

            cycles = _segment_squat_cycles(feats, valid_mask, timestamps_ms)
            if not cycles:
                excluded_videos.append(
                    {
                        "video_path": video_rel,
                        "participant_id": row["participant_id"],
                        "form_label": row["form_label"],
                        "reason": "No reliable squat repetition cycles segmented",
                        "valid_frames": int(np.sum(valid_mask)),
                        "total_frames": int(len(valid_mask)),
                    }
                )
                continue

            label_int = 1 if row["form_label"] == "CORRECT" else 0
            for c_idx, (s_frame, e_frame, valid_cycle_feats, duration_sec) in enumerate(cycles):
                seq = resample_sequence(valid_cycle_feats, target_length=SEQUENCE_LENGTH)
                tab = extract_tabular_features(seq, duration_sec=duration_sec)
                if not (np.all(np.isfinite(seq)) and np.all(np.isfinite(tab))):
                    continue

                sequence_list.append(seq)
                tabular_list.append(tab)
                labels_list.append(label_int)
                cycle_records.append(
                    {
                        "cycle_id": f"{stem}__rep_{c_idx + 1:02d}",
                        "video_path": video_rel,
                        "participant_id": row["participant_id"],
                        "form_label": row["form_label"],
                        "label_int": label_int,
                        "start_frame": int(s_frame),
                        "end_frame": int(e_frame),
                        "raw_valid_frames": int(len(valid_cycle_feats)),
                        "duration_sec": round(duration_sec, 3),
                        "weak_supervision": "Inherited from video-level Fitness-7 label",
                    }
                )
    finally:
        if estimator is not None:
            estimator.close()

    if not cycle_records:
        raise RuntimeError("Zero squat repetition cycles were extracted from the dataset.")

    splits_info = _create_participant_splits(cycle_records)
    part_to_split = splits_info["participant_to_split"]
    split_array = np.array([part_to_split[r["participant_id"]] for r in cycle_records])
    for rec in cycle_records:
        rec["split"] = part_to_split[rec["participant_id"]]

    X_seq = np.stack(sequence_list, axis=0).astype(np.float32)
    X_tab = np.stack(tabular_list, axis=0).astype(np.float32)
    y_arr = np.array(labels_list, dtype=np.int64)
    participants_arr = np.array([r["participant_id"] for r in cycle_records])
    video_paths_arr = np.array([r["video_path"] for r in cycle_records])
    cycle_ids_arr = np.array([r["cycle_id"] for r in cycle_records])

    np.savez_compressed(
        sequences_dir / "squat_dataset.npz",
        X_seq=X_seq,
        X_tab=X_tab,
        y=y_arr,
        split=split_array,
        participant_id=participants_arr,
        video_path=video_paths_arr,
        cycle_id=cycle_ids_arr,
        sequence_feature_names=np.array(SEQUENCE_FEATURE_NAMES),
        tabular_feature_names=np.array(TABULAR_FEATURE_NAMES),
    )

    cycles_csv_path = sequences_dir / "cycles_index.csv"
    with cycles_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cycle_records[0].keys()))
        writer.writeheader()
        writer.writerows(cycle_records)

    splits_path = processed_dir / "splits.json"
    summary = {
        "total_clean_side_videos": len(valid_videos),
        "newly_extracted_videos": processed_videos_count,
        "cached_videos_reused": cached_videos_count,
        "excluded_videos_count": len(excluded_videos),
        "excluded_videos": excluded_videos,
        "total_extracted_cycles": len(cycle_records),
        "sequence_shape": list(X_seq.shape),
        "tabular_shape": list(X_tab.shape),
        "class_distribution": dict(sorted(Counter(r["form_label"] for r in cycle_records).items())),
        "splits": splits_info["splits"],
        "participant_to_split": part_to_split,
        "weak_supervision_note": (
            "Labels on extracted squat cycles are weak supervision inherited from "
            "video-level Fitness-7 good/bad labels, not cycle-level human annotations."
        ),
    }
    splits_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess Fitness-7 side-view squat videos.")
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--min-visibility", type=float, default=DEFAULT_MIN_VISIBILITY)
    parser.add_argument("--force", action="store_true", help="Re-extract cached video features.")
    args = parser.parse_args()

    summary = preprocess_squat_dataset(
        sample_stride=args.sample_stride,
        min_visibility=args.min_visibility,
        force_reextract=args.force,
    )
    print(
        json.dumps(
            {
                "total_clean_side_videos": summary["total_clean_side_videos"],
                "excluded_videos_count": summary["excluded_videos_count"],
                "total_extracted_cycles": summary["total_extracted_cycles"],
                "sequence_shape": summary["sequence_shape"],
                "tabular_shape": summary["tabular_shape"],
                "splits": summary["splits"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
