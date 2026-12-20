"""Shared pose feature extraction, coordinate normalization, and sequence helpers.

Used identically by offline Fitness-7 dataset preprocessing/training and real-time
webcam inference in posture_analysis.py so there is zero train/inference skew.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from angle_calculation import calculate_angle, calculate_vertical_inclination
from pose_estimation import PoseDetectionResult, PoseLandmarkPoint


SEQUENCE_LENGTH = 32
DEFAULT_MIN_VISIBILITY = 0.4
_SCALE_EPSILON = 1e-6

SEQUENCE_FEATURE_NAMES: Tuple[str, ...] = (
    "knee_angle",
    "hip_angle",
    "torso_inclination",
    "thigh_inclination",
    "shin_inclination",
    "hip_height_norm",
    "shoulder_height_norm",
    "shoulder_dx_norm",
    "shoulder_dy_norm",
    "knee_dx_norm",
    "knee_dy_norm",
    "ankle_dx_norm",
    "ankle_dy_norm",
    "mean_visibility",
)

_SUMMARY_BASE_INDICES: Tuple[Tuple[str, int], ...] = (
    ("knee_angle", 0),
    ("hip_angle", 1),
    ("torso_inclination", 2),
    ("thigh_inclination", 3),
    ("shin_inclination", 4),
    ("hip_height_norm", 5),
    ("shoulder_height_norm", 6),
    ("knee_dx_norm", 9),
)

_VELOCITY_BASE_INDICES: Tuple[Tuple[str, int], ...] = (
    ("knee_angle", 0),
    ("hip_angle", 1),
    ("torso_inclination", 2),
)


def _build_tabular_feature_names() -> Tuple[str, ...]:
    names: List[str] = []
    for col_name, _ in _SUMMARY_BASE_INDICES:
        names.extend(
            [
                f"{col_name}_min",
                f"{col_name}_max",
                f"{col_name}_mean",
                f"{col_name}_std",
                f"{col_name}_range",
                f"{col_name}_at_bottom",
                f"{col_name}_start",
                f"{col_name}_end",
            ]
        )
    for col_name, _ in _VELOCITY_BASE_INDICES:
        names.extend(
            [
                f"{col_name}_vel_max_abs",
                f"{col_name}_vel_mean_abs",
                f"{col_name}_vel_std",
            ]
        )
    names.extend(
        [
            "duration_sec",
            "descent_fraction",
            "ascent_descent_ratio",
            "mean_visibility_min",
            "mean_visibility_mean",
        ]
    )
    return tuple(names)


TABULAR_FEATURE_NAMES: Tuple[str, ...] = _build_tabular_feature_names()


@dataclass(frozen=True)
class FrameSquatFeatures:
    """Extracted frame-level normalized pose features for a single reliable frame."""

    features: np.ndarray
    active_side: str
    knee_angle: float
    hip_angle: float
    torso_inclination: float
    mean_visibility: float
    timestamp_ms: int


def _is_usable(point: Optional[PoseLandmarkPoint], min_visibility: float) -> bool:
    if point is None:
        return False
    coords_valid = (
        math.isfinite(point.x)
        and math.isfinite(point.y)
        and -0.1 <= point.x <= 1.1
        and -0.1 <= point.y <= 1.1
    )
    return coords_valid and point.visibility >= min_visibility


def select_best_squat_side(
    pose_result: PoseDetectionResult,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
    preferred_side: Optional[str] = None,
) -> Optional[Tuple[str, Dict[str, PoseLandmarkPoint], float]]:
    """Select the most reliably visible side ('LEFT' or 'RIGHT') for side-view squats."""
    if not pose_result.detected:
        return None

    candidates = []
    for side in ("LEFT", "RIGHT"):
        pts: Dict[str, PoseLandmarkPoint] = {}
        valid = True
        for suffix in ("SHOULDER", "HIP", "KNEE", "ANKLE"):
            pt = pose_result.get_landmark(f"{side}_{suffix}")
            if not _is_usable(pt, min_visibility):
                valid = False
                break
            assert pt is not None
            pts[suffix] = pt
        if not valid:
            continue

        avg_vis = sum(pt.visibility for pt in pts.values()) / len(pts)
        tie_breaker = 0.02 if side == preferred_side else 0.0
        candidates.append((avg_vis + tie_breaker, avg_vis, side, pts))

    if not candidates:
        return None

    _, best_avg_vis, best_side, best_pts = max(candidates, key=lambda item: item[0])
    return best_side, best_pts, best_avg_vis


def _infer_facing_sign(
    pose_result: PoseDetectionResult,
    side: str,
    shoulder_px: Tuple[float, float],
    hip_px: Tuple[float, float],
    knee_px: Tuple[float, float],
    ankle_px: Tuple[float, float],
    min_visibility: float,
) -> float:
    """Infer horizontal facing direction (+1 right-facing, -1 left-facing)."""
    width = float(pose_result.frame_width)
    foot_index = pose_result.get_landmark(f"{side}_FOOT_INDEX")
    heel = pose_result.get_landmark(f"{side}_HEEL")
    if _is_usable(foot_index, min_visibility * 0.8) and _is_usable(heel, min_visibility * 0.8):
        assert foot_index is not None and heel is not None
        diff = (foot_index.x - heel.x) * width
        if abs(diff) > 2.0:
            return 1.0 if diff >= 0.0 else -1.0

    knee_vs_ankle = knee_px[0] - ankle_px[0]
    if abs(knee_vs_ankle) > 2.0:
        return 1.0 if knee_vs_ankle >= 0.0 else -1.0

    shoulder_vs_hip = shoulder_px[0] - hip_px[0]
    if abs(shoulder_vs_hip) > 2.0:
        return 1.0 if shoulder_vs_hip >= 0.0 else -1.0
    return 1.0


def extract_frame_squat_features(
    pose_result: PoseDetectionResult,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
    preferred_side: Optional[str] = None,
) -> Optional[FrameSquatFeatures]:
    """Compute the 14-element normalized squat feature vector for one PoseDetectionResult."""
    selection = select_best_squat_side(
        pose_result,
        min_visibility=min_visibility,
        preferred_side=preferred_side,
    )
    if selection is None:
        return None

    side, pts, mean_vis = selection
    w = pose_result.frame_width
    h = pose_result.frame_height
    if w <= 0 or h <= 0:
        return None

    shoulder = pts["SHOULDER"]
    hip = pts["HIP"]
    knee = pts["KNEE"]
    ankle = pts["ANKLE"]

    knee_angle = calculate_angle(hip, knee, ankle, w, h, min_visibility)
    hip_angle = calculate_angle(shoulder, hip, knee, w, h, min_visibility)
    torso_incl = calculate_vertical_inclination(hip, shoulder, w, h, min_visibility)
    thigh_incl = calculate_vertical_inclination(knee, hip, w, h, min_visibility)
    shin_incl = calculate_vertical_inclination(ankle, knee, w, h, min_visibility)

    if (
        knee_angle is None
        or hip_angle is None
        or torso_incl is None
        or thigh_incl is None
        or shin_incl is None
    ):
        return None

    sh_px = (shoulder.x * float(w), shoulder.y * float(h))
    hp_px = (hip.x * float(w), hip.y * float(h))
    kn_px = (knee.x * float(w), knee.y * float(h))
    ak_px = (ankle.x * float(w), ankle.y * float(h))

    torso_len = math.hypot(sh_px[0] - hp_px[0], sh_px[1] - hp_px[1])
    thigh_len = math.hypot(hp_px[0] - kn_px[0], hp_px[1] - kn_px[1])
    shin_len = math.hypot(kn_px[0] - ak_px[0], kn_px[1] - ak_px[1])
    body_scale = torso_len + thigh_len + shin_len
    if body_scale <= _SCALE_EPSILON:
        return None

    facing = _infer_facing_sign(pose_result, side, sh_px, hp_px, kn_px, ak_px, min_visibility)

    hip_height_norm = (ak_px[1] - hp_px[1]) / body_scale
    shoulder_height_norm = (ak_px[1] - sh_px[1]) / body_scale

    sh_dx_norm = ((sh_px[0] - hp_px[0]) * facing) / body_scale
    sh_dy_norm = (sh_px[1] - hp_px[1]) / body_scale
    kn_dx_norm = ((kn_px[0] - hp_px[0]) * facing) / body_scale
    kn_dy_norm = (kn_px[1] - hp_px[1]) / body_scale
    ak_dx_norm = ((ak_px[0] - hp_px[0]) * facing) / body_scale
    ak_dy_norm = (ak_px[1] - hp_px[1]) / body_scale

    vec = np.array(
        [
            knee_angle,
            hip_angle,
            torso_incl,
            thigh_incl,
            shin_incl,
            hip_height_norm,
            shoulder_height_norm,
            sh_dx_norm,
            sh_dy_norm,
            kn_dx_norm,
            kn_dy_norm,
            ak_dx_norm,
            ak_dy_norm,
            mean_vis,
        ],
        dtype=np.float32,
    )
    if not np.all(np.isfinite(vec)):
        return None

    return FrameSquatFeatures(
        features=vec,
        active_side=side,
        knee_angle=knee_angle,
        hip_angle=hip_angle,
        torso_inclination=torso_incl,
        mean_visibility=mean_vis,
        timestamp_ms=pose_result.timestamp_ms,
    )


def resample_sequence(
    frames: np.ndarray,
    target_length: int = SEQUENCE_LENGTH,
) -> np.ndarray:
    """Chronologically resample a (N, F) feature sequence to (target_length, F)."""
    if frames.ndim != 2 or frames.shape[0] < 2:
        raise ValueError(f"Expected 2D sequence with at least 2 frames, got {frames.shape}.")

    num_frames, num_features = frames.shape
    if num_frames == target_length:
        return frames.astype(np.float32, copy=True)

    src_x = np.linspace(0.0, 1.0, num_frames, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, target_length, dtype=np.float64)
    out = np.empty((target_length, num_features), dtype=np.float32)
    for col in range(num_features):
        out[:, col] = np.interp(dst_x, src_x, frames[:, col]).astype(np.float32)
    return out


def extract_tabular_features(
    sequence: np.ndarray,
    duration_sec: float,
) -> np.ndarray:
    """Compute fixed-length temporal summary features from a (T, F) sequence."""
    if sequence.ndim != 2 or sequence.shape[0] < 2 or sequence.shape[1] != len(SEQUENCE_FEATURE_NAMES):
        raise ValueError(
            f"Expected sequence of shape (T>=2, {len(SEQUENCE_FEATURE_NAMES)}), got {sequence.shape}."
        )

    t_steps = sequence.shape[0]
    bottom_idx = int(np.argmin(sequence[:, 0]))  # min knee angle
    dt = max(float(duration_sec), 0.1) / max(t_steps - 1, 1)

    values: List[float] = []
    for _, col_idx in _SUMMARY_BASE_INDICES:
        col = sequence[:, col_idx].astype(np.float64)
        col_min = float(np.min(col))
        col_max = float(np.max(col))
        values.extend(
            [
                col_min,
                col_max,
                float(np.mean(col)),
                float(np.std(col)),
                col_max - col_min,
                float(col[bottom_idx]),
                float(col[0]),
                float(col[-1]),
            ]
        )

    for _, col_idx in _VELOCITY_BASE_INDICES:
        vel = np.diff(sequence[:, col_idx].astype(np.float64)) / dt
        values.extend(
            [
                float(np.max(np.abs(vel))),
                float(np.mean(np.abs(vel))),
                float(np.std(vel)),
            ]
        )

    descent_frames = max(bottom_idx, 1)
    ascent_frames = max(t_steps - 1 - bottom_idx, 1)
    vis_col = sequence[:, 13].astype(np.float64)

    values.extend(
        [
            float(duration_sec),
            float(bottom_idx) / float(t_steps - 1),
            float(ascent_frames) / float(descent_frames),
            float(np.min(vis_col)),
            float(np.mean(vis_col)),
        ]
    )

    arr = np.array(values, dtype=np.float32)
    if arr.shape[0] != len(TABULAR_FEATURE_NAMES):
        raise AssertionError("Mismatch between extracted feature vector and TABULAR_FEATURE_NAMES.")
    return arr
