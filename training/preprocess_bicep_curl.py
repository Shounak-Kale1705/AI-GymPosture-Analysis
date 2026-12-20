"""Phase 2 & Phase 6: Preprocess Fitness-7 front-view Bicep Curl videos and split participants."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

import cv2
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pose_estimation import PoseEstimator
from training.annotate_bicep_curl_reps import generate_candidate_annotations
from training.bicep_curl_utils import (
    BICEP_SEQ_FEATURE_NAMES,
    BICEP_SEQUENCE_LENGTH,
    BICEP_TABULAR_FEATURE_NAMES,
    DEFAULT_BICEP_MIN_VISIBILITY,
    extract_arm_curl_metrics,
    extract_bicep_tabular_features,
    extract_frame_bicep_features,
    resample_bicep_sequence,
)


DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "BicepCurl" / "manifest.csv"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "BicepCurl"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"


def _load_valid_front_videos(manifest_path: Path) -> List[dict]:
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found at '{manifest_path}'. Run training/inspect_bicep_curl.py first."
        )
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row["camera_viewpoint"] == "front"
            and row["validation_status"] == "VALID"
            and row["form_label"] in ("CORRECT", "INCORRECT")
        ]


def _extract_video_features(
    video_path: Path,
    estimator: PoseEstimator,
    sample_stride: int,
    min_visibility: float,
    start_timestamp_ms: int,
) -> tuple[dict, int]:
    """Extract chronological bilateral & single-arm curl features from one video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video '{video_path}'.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    if fps <= 0:
        fps = 15.0

    num_feats = len(BICEP_SEQ_FEATURE_NAMES)
    seq_features: List[np.ndarray] = []
    bilateral_valid: List[bool] = []
    left_angles: List[float] = []
    right_angles: List[float] = []
    left_upper: List[float] = []
    right_upper: List[float] = []
    left_valid: List[bool] = []
    right_valid: List[bool] = []
    torso_angles: List[float] = []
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
                bi = extract_frame_bicep_features(pose_res, min_visibility=min_visibility)
                l_arm = extract_arm_curl_metrics(pose_res, "LEFT", min_visibility=min_visibility)
                r_arm = extract_arm_curl_metrics(pose_res, "RIGHT", min_visibility=min_visibility)

                if bi is not None:
                    seq_features.append(bi.features)
                    bilateral_valid.append(True)
                    torso_angles.append(bi.torso_inclination)
                else:
                    seq_features.append(np.full((num_feats,), np.nan, dtype=np.float32))
                    bilateral_valid.append(False)
                    torso_angles.append(
                        l_arm.torso_inclination
                        if l_arm is not None
                        else (r_arm.torso_inclination if r_arm is not None else np.nan)
                    )

                left_angles.append(l_arm.elbow_angle if l_arm is not None else np.nan)
                left_upper.append(l_arm.upper_arm_angle if l_arm is not None else np.nan)
                left_valid.append(l_arm is not None)

                right_angles.append(r_arm.elbow_angle if r_arm is not None else np.nan)
                right_upper.append(r_arm.upper_arm_angle if r_arm is not None else np.nan)
                right_valid.append(r_arm is not None)

                timestamps_ms.append(ts_ms)

            frame_idx += 1
    finally:
        cap.release()

    payload = {
        "features": np.stack(seq_features, axis=0)
        if seq_features
        else np.zeros((0, num_feats), dtype=np.float32),
        "bilateral_valid": np.array(bilateral_valid, dtype=bool),
        "left_elbow_angle": np.array(left_angles, dtype=np.float32),
        "right_elbow_angle": np.array(right_angles, dtype=np.float32),
        "left_upper_arm_angle": np.array(left_upper, dtype=np.float32),
        "right_upper_arm_angle": np.array(right_upper, dtype=np.float32),
        "left_arm_valid": np.array(left_valid, dtype=bool),
        "right_arm_valid": np.array(right_valid, dtype=bool),
        "torso_inclination": np.array(torso_angles, dtype=np.float32),
        "timestamps_ms": np.array(timestamps_ms, dtype=np.int64),
        "effective_fps": np.array([fps / float(sample_stride)], dtype=np.float32),
    }
    return payload, last_ts + 5000


def _create_participant_splits(video_records: List[dict], seed: int = 42) -> dict:
    """Split front-view participants into ~70% train / ~15% val / ~15% test with zero overlap."""
    groups = np.array([r["participant_id"] for r in video_records])
    y = np.array([1 if r["form_label"] == "CORRECT" else 0 for r in video_records])

    def _has_both(idxs: np.ndarray) -> bool:
        vals = set(y[idxs].tolist())
        return 0 in vals and 1 in vals

    best_split = None
    for offset in range(100):
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.33, random_state=seed + offset)
        tr_idx, tmp_idx = next(gss1.split(np.zeros(len(y)), y, groups))
        if not (_has_both(tr_idx) and _has_both(tmp_idx)):
            continue

        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + offset)
        va_rel, te_rel = next(gss2.split(np.zeros(len(tmp_idx)), y[tmp_idx], groups[tmp_idx]))
        va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]
        if not (_has_both(va_idx) and _has_both(te_idx)):
            continue

        imbalance = abs(float(np.mean(y[va_idx])) - 0.5) + abs(float(np.mean(y[te_idx])) - 0.5)
        if best_split is None or imbalance < best_split[0]:
            best_split = (imbalance, tr_idx, va_idx, te_idx)

    if best_split is None:
        raise RuntimeError("Unable to construct balanced participant-wise Bicep Curl splits.")

    _, tr_idx, va_idx, te_idx = best_split
    part_to_split: Dict[str, str] = {}
    for idx in tr_idx:
        part_to_split[video_records[idx]["participant_id"]] = "train"
    for idx in va_idx:
        part_to_split[video_records[idx]["participant_id"]] = "val"
    for idx in te_idx:
        part_to_split[video_records[idx]["participant_id"]] = "test"

    tr_p = {video_records[i]["participant_id"] for i in tr_idx}
    va_p = {video_records[i]["participant_id"] for i in va_idx}
    te_p = {video_records[i]["participant_id"] for i in te_idx}
    assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p)

    splits_summary = {}
    for name, idxs in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
        subjs = sorted({video_records[i]["participant_id"] for i in idxs})
        counts = Counter(video_records[i]["form_label"] for i in idxs)
        splits_summary[name] = {
            "participants": subjs,
            "participant_count": len(subjs),
            "video_count": int(len(idxs)),
            "class_distribution": dict(sorted(counts.items())),
        }
    return {"participant_to_split": part_to_split, "splits": splits_summary}


def preprocess_bicep_curl_dataset(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    sample_stride: int = 1,
    min_visibility: float = DEFAULT_BICEP_MIN_VISIBILITY,
    force_reextract: bool = False,
) -> dict:
    """Extract landmarks/features for front-view Bicep Curl videos and build participant splits."""
    valid_videos = _load_valid_front_videos(manifest_path)
    features_dir = processed_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    estimator: Optional[PoseEstimator] = None
    next_ts = 1000
    cached_count = 0
    extracted_count = 0

    seq_list: List[np.ndarray] = []
    tab_list: List[np.ndarray] = []
    labels_list: List[int] = []
    video_records: List[dict] = []
    excluded_videos: List[dict] = []

    try:
        for row in valid_videos:
            video_rel = row["full_video_path"]
            video_abs = PROJECT_ROOT / video_rel
            stem = Path(video_rel).stem
            cache_path = features_dir / f"{stem}.npz"

            if cache_path.is_file() and not force_reextract:
                data = np.load(cache_path, allow_pickle=False)
                feats = data["features"]
                bi_valid = data["bilateral_valid"]
                ts = data["timestamps_ms"]
                cached_count += 1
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
                bi_valid = payload["bilateral_valid"]
                ts = payload["timestamps_ms"]
                extracted_count += 1

            valid_frames = feats[bi_valid]
            valid_ts = ts[bi_valid]
            if len(valid_frames) < 20:
                excluded_videos.append(
                    {
                        "video_path": video_rel,
                        "participant_id": row["participant_id"],
                        "reason": f"Insufficient reliable bilateral frames ({len(valid_frames)})",
                    }
                )
                continue

            duration_sec = max(float(valid_ts[-1] - valid_ts[0]) / 1000.0, float(len(valid_frames)) / 15.0)
            seq = resample_bicep_sequence(valid_frames, target_length=BICEP_SEQUENCE_LENGTH)
            tab = extract_bicep_tabular_features(valid_frames, duration_sec=duration_sec)
            if not (np.all(np.isfinite(seq)) and np.all(np.isfinite(tab))):
                excluded_videos.append(
                    {"video_path": video_rel, "participant_id": row["participant_id"], "reason": "Non-finite features"}
                )
                continue

            label_int = 1 if row["form_label"] == "CORRECT" else 0
            seq_list.append(seq)
            tab_list.append(tab)
            labels_list.append(label_int)
            video_records.append(
                {
                    "video_id": stem,
                    "video_path": video_rel,
                    "participant_id": row["participant_id"],
                    "form_label": row["form_label"],
                    "label_int": label_int,
                    "valid_frames": int(len(valid_frames)),
                    "total_frames": int(len(feats)),
                    "duration_sec": round(duration_sec, 3),
                }
            )
    finally:
        if estimator is not None:
            estimator.close()

    splits_info = _create_participant_splits(video_records)
    part_to_split = splits_info["participant_to_split"]
    split_arr = np.array([part_to_split[r["participant_id"]] for r in video_records])
    for rec in video_records:
        rec["split"] = part_to_split[rec["participant_id"]]

    X_seq = np.stack(seq_list, axis=0).astype(np.float32)
    X_tab = np.stack(tab_list, axis=0).astype(np.float32)
    y_arr = np.array(labels_list, dtype=np.int64)
    participants_arr = np.array([r["participant_id"] for r in video_records])
    video_paths_arr = np.array([r["video_path"] for r in video_records])
    video_ids_arr = np.array([r["video_id"] for r in video_records])

    np.savez_compressed(
        processed_dir / "bicep_curl_dataset.npz",
        X_seq=X_seq,
        X_tab=X_tab,
        y=y_arr,
        split=split_arr,
        participant_id=participants_arr,
        video_path=video_paths_arr,
        video_id=video_ids_arr,
        sequence_feature_names=np.array(BICEP_SEQ_FEATURE_NAMES),
        tabular_feature_names=np.array(BICEP_TABULAR_FEATURE_NAMES),
    )

    # Also generate AUTO_PROPOSED candidate repetition annotations (never marked HUMAN_VERIFIED).
    proposals = generate_candidate_annotations(
        manifest_path=manifest_path,
        features_dir=features_dir,
        output_csv=processed_dir / "rep_annotations.csv",
        preserve_human_verified=True,
    )

    summary = {
        "total_valid_front_videos": len(valid_videos),
        "newly_extracted_videos": extracted_count,
        "cached_videos_reused": cached_count,
        "excluded_videos": excluded_videos,
        "usable_video_samples": len(video_records),
        "sequence_shape": list(X_seq.shape),
        "tabular_shape": list(X_tab.shape),
        "candidate_rep_proposals_count": len(proposals),
        "splits": splits_info["splits"],
        "participant_to_split": part_to_split,
        "video_records": video_records,
    }
    (processed_dir / "splits.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess Fitness-7 front-view Bicep Curl videos.")
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    summary = preprocess_bicep_curl_dataset(
        sample_stride=args.sample_stride,
        force_reextract=args.force,
    )
    print(
        json.dumps(
            {
                "usable_video_samples": summary["usable_video_samples"],
                "sequence_shape": summary["sequence_shape"],
                "tabular_shape": summary["tabular_shape"],
                "candidate_rep_proposals_count": summary["candidate_rep_proposals_count"],
                "splits": summary["splits"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
