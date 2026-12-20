"""Shared Abs (Standing Side Bends / Obliques) landmark extraction and sequence helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from pose_estimation import PoseDetectionResult, PoseLandmarkPoint


ABS_SEQUENCE_LENGTH = 32
DEFAULT_ABS_MIN_VISIBILITY = 0.4
_SCALE_EPSILON = 1e-6

ABS_SEQ_FEATURE_NAMES: Tuple[str, ...] = (
    "abs_torso_inclination",
    "signed_torso_inclination",
    "shoulder_tilt_deg",
    "abs_shoulder_tilt_deg",
    "hip_tilt_deg",
    "abs_hip_tilt_deg",
    "left_oblique_ratio",
    "right_oblique_ratio",
    "oblique_asymmetry",
    "mid_shoulder_dx_norm",
    "mid_shoulder_dy_norm",
    "left_wrist_hip_dy_norm",
    "right_wrist_hip_dy_norm",
    "mean_visibility",
)

_SUMMARY_BASE_INDICES: Tuple[Tuple[str, int], ...] = (
    ("abs_torso_inclination", 0),
    ("signed_torso_inclination", 1),
    ("abs_shoulder_tilt_deg", 3),
    ("abs_hip_tilt_deg", 5),
    ("left_oblique_ratio", 6),
    ("right_oblique_ratio", 7),
    ("oblique_asymmetry", 8),
    ("mid_shoulder_dx_norm", 9),
)

_VELOCITY_BASE_INDICES: Tuple[Tuple[str, int], ...] = (
    ("signed_torso_inclination", 1),
    ("abs_shoulder_tilt_deg", 3),
    ("oblique_asymmetry", 8),
)


def _build_tabular_names() -> Tuple[str, ...]:
    names: List[str] = []
    for col_name, _ in _SUMMARY_BASE_INDICES:
        names.extend(
            [
                f"{col_name}_min",
                f"{col_name}_max",
                f"{col_name}_mean",
                f"{col_name}_std",
                f"{col_name}_range",
                f"{col_name}_at_peak",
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
            "bend_fraction",
            "mean_visibility_min",
            "mean_visibility_mean",
        ]
    )
    return tuple(names)


ABS_TABULAR_FEATURE_NAMES: Tuple[str, ...] = _build_tabular_names()


@dataclass(frozen=True)
class FrameAbsFeatures:
    """Extracted frame-level normalized lateral-bend abs features."""

    features: np.ndarray
    abs_torso_inclination: float
    signed_torso_inclination: float
    shoulder_tilt_deg: float
    hip_tilt_deg: float
    oblique_asymmetry: float
    mean_visibility: float
    timestamp_ms: int


def is_landmark_usable(point: Optional[PoseLandmarkPoint], min_visibility: float) -> bool:
    """Return True if a landmark has finite in-frame coordinates and adequate visibility."""
    if point is None:
        return False
    coords_valid = (
        math.isfinite(point.x)
        and math.isfinite(point.y)
        and -0.1 <= point.x <= 1.1
        and -0.1 <= point.y <= 1.1
    )
    return coords_valid and point.visibility >= min_visibility


def extract_frame_abs_features(
    pose_result: PoseDetectionResult,
    min_visibility: float = DEFAULT_ABS_MIN_VISIBILITY,
) -> Optional[FrameAbsFeatures]:
    """Extract normalized 14-feature front-view lateral-bend abs vector for one frame."""
    if not pose_result.detected:
        return None

    pts: Dict[str, PoseLandmarkPoint] = {}
    for name in ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP"):
        pt = pose_result.get_landmark(name)
        if not is_landmark_usable(pt, min_visibility):
            return None
        assert pt is not None
        pts[name] = pt

    width = float(max(pose_result.frame_width, 1))
    height = float(max(pose_result.frame_height, 1))

    ls, rs = pts["LEFT_SHOULDER"], pts["RIGHT_SHOULDER"]
    lh, rh = pts["LEFT_HIP"], pts["RIGHT_HIP"]

    sh_width = math.hypot((ls.x - rs.x) * width, (ls.y - rs.y) * height)
    mid_sh_x, mid_sh_y = 0.5 * (ls.x + rs.x), 0.5 * (ls.y + rs.y)
    mid_hip_x, mid_hip_y = 0.5 * (lh.x + rh.x), 0.5 * (lh.y + rh.y)
    torso_vec_x = (mid_sh_x - mid_hip_x) * width
    torso_vec_y = (mid_sh_y - mid_hip_y) * height
    torso_h = math.hypot(torso_vec_x, torso_vec_y)
    if torso_h <= _SCALE_EPSILON:
        return None

    # Reject non-upright/fallen poses during video entry/exit (upright person has shoulder above hip).
    if torso_vec_y >= -0.1 * torso_h:
        return None

    scale = max(sh_width, torso_h, _SCALE_EPSILON)
    signed_inc = math.degrees(math.atan2(torso_vec_x, max(-torso_vec_y, _SCALE_EPSILON)))
    abs_inc = abs(signed_inc)

    sh_dx = (ls.x - rs.x) * width
    sh_dy = (ls.y - rs.y) * height
    if sh_dx < 0:
        sh_dx, sh_dy = -sh_dx, -sh_dy
    sh_tilt = math.degrees(math.atan2(sh_dy, max(abs(sh_dx), _SCALE_EPSILON)))

    hip_dx = (lh.x - rh.x) * width
    hip_dy = (lh.y - rh.y) * height
    if hip_dx < 0:
        hip_dx, hip_dy = -hip_dx, -hip_dy
    hip_tilt = math.degrees(math.atan2(hip_dy, max(abs(hip_dx), _SCALE_EPSILON)))

    l_oblique = math.hypot((ls.x - lh.x) * width, (ls.y - lh.y) * height) / max(torso_h, _SCALE_EPSILON)
    r_oblique = math.hypot((rs.x - rh.x) * width, (rs.y - rh.y) * height) / max(torso_h, _SCALE_EPSILON)
    oblique_asym = l_oblique - r_oblique

    lw = pose_result.get_landmark("LEFT_WRIST")
    rw = pose_result.get_landmark("RIGHT_WRIST")
    l_wy_norm = (
        ((lh.y - lw.y) * height) / scale
        if is_landmark_usable(lw, min_visibility * 0.7) and lw is not None
        else 0.0
    )
    r_wy_norm = (
        ((rh.y - rw.y) * height) / scale
        if is_landmark_usable(rw, min_visibility * 0.7) and rw is not None
        else 0.0
    )

    vis_values = [pt.visibility for pt in pts.values()]
    mean_vis = float(sum(vis_values) / len(vis_values))

    features = np.array(
        [
            abs_inc,
            signed_inc,
            sh_tilt,
            abs(sh_tilt),
            hip_tilt,
            abs(hip_tilt),
            l_oblique,
            r_oblique,
            oblique_asym,
            torso_vec_x / scale,
            (-torso_vec_y) / scale,
            l_wy_norm,
            r_wy_norm,
            mean_vis,
        ],
        dtype=np.float32,
    )
    if not np.all(np.isfinite(features)):
        return None

    return FrameAbsFeatures(
        features=features,
        abs_torso_inclination=abs_inc,
        signed_torso_inclination=signed_inc,
        shoulder_tilt_deg=sh_tilt,
        hip_tilt_deg=hip_tilt,
        oblique_asymmetry=oblique_asym,
        mean_visibility=mean_vis,
        timestamp_ms=pose_result.timestamp_ms,
    )


def resample_abs_sequence(
    frames: np.ndarray,
    target_length: int = ABS_SEQUENCE_LENGTH,
) -> np.ndarray:
    """Linearly resample a (T, F) trajectory to fixed target_length."""
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("Expected at least 2 valid frames for sequence resampling.")
    t_orig = np.linspace(0.0, 1.0, num=arr.shape[0], dtype=np.float64)
    t_new = np.linspace(0.0, 1.0, num=target_length, dtype=np.float64)
    out = np.empty((target_length, arr.shape[1]), dtype=np.float32)
    for col in range(arr.shape[1]):
        out[:, col] = np.interp(t_new, t_orig, arr[:, col]).astype(np.float32)
    return out


def extract_abs_tabular_features(sequence: np.ndarray, duration_sec: float) -> np.ndarray:
    """Compute fixed-length cycle summary features from a (T, 14) abs sequence."""
    seq = np.asarray(sequence, dtype=np.float64)
    if seq.ndim != 2 or seq.shape[0] < 2 or seq.shape[1] != len(ABS_SEQ_FEATURE_NAMES):
        raise ValueError(f"Expected (T, {len(ABS_SEQ_FEATURE_NAMES)}) sequence array.")

    dur = max(float(duration_sec), 1e-3)
    dt = dur / float(max(seq.shape[0] - 1, 1))
    peak_idx = int(np.argmax(seq[:, 0]))  # Peak lateral bend inclination

    feats: List[float] = []
    for _, idx in _SUMMARY_BASE_INDICES:
        col = seq[:, idx]
        col_min = float(np.min(col))
        col_max = float(np.max(col))
        feats.extend(
            [
                col_min,
                col_max,
                float(np.mean(col)),
                float(np.std(col)),
                col_max - col_min,
                float(col[peak_idx]),
                float(col[0]),
                float(col[-1]),
            ]
        )
    for _, idx in _VELOCITY_BASE_INDICES:
        vel = np.diff(seq[:, idx]) / dt
        feats.extend(
            [
                float(np.max(np.abs(vel))),
                float(np.mean(np.abs(vel))),
                float(np.std(vel)),
            ]
        )
    bend_fraction = float(peak_idx) / float(max(seq.shape[0] - 1, 1))
    vis_col = seq[:, 13]
    feats.extend([dur, bend_fraction, float(np.min(vis_col)), float(np.mean(vis_col))])
    return np.asarray(feats, dtype=np.float32)
