"""Shared Shoulders (Overhead Press) landmark extraction, normalization, and sequence helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from angle_calculation import calculate_angle, calculate_vertical_inclination
from pose_estimation import PoseDetectionResult, PoseLandmarkPoint


SHOULDER_SEQUENCE_LENGTH = 32
DEFAULT_SHOULDER_MIN_VISIBILITY = 0.4
_SCALE_EPSILON = 1e-6

SHOULDER_SEQ_FEATURE_NAMES: Tuple[str, ...] = (
    "left_elbow_angle",
    "right_elbow_angle",
    "mean_elbow_angle",
    "elbow_asymmetry",
    "left_shoulder_abduction",
    "right_shoulder_abduction",
    "mean_shoulder_abduction",
    "shoulder_abduction_asymmetry",
    "left_wrist_above_shoulder_norm",
    "right_wrist_above_shoulder_norm",
    "left_elbow_above_shoulder_norm",
    "right_elbow_above_shoulder_norm",
    "left_wrist_shoulder_dx_norm",
    "right_wrist_shoulder_dx_norm",
    "torso_inclination",
    "shoulder_tilt_deg",
    "shoulder_hip_ratio",
    "mean_visibility",
)

_SUMMARY_BASE_INDICES: Tuple[Tuple[str, int], ...] = (
    ("left_elbow_angle", 0),
    ("right_elbow_angle", 1),
    ("mean_elbow_angle", 2),
    ("elbow_asymmetry", 3),
    ("left_shoulder_abduction", 4),
    ("right_shoulder_abduction", 5),
    ("mean_shoulder_abduction", 6),
    ("shoulder_abduction_asymmetry", 7),
    ("left_wrist_above_shoulder_norm", 8),
    ("right_wrist_above_shoulder_norm", 9),
    ("torso_inclination", 14),
    ("shoulder_tilt_deg", 15),
)

_VELOCITY_BASE_INDICES: Tuple[Tuple[str, int], ...] = (
    ("mean_elbow_angle", 2),
    ("mean_shoulder_abduction", 6),
    ("torso_inclination", 14),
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
            "concentric_fraction",
            "mean_visibility_min",
            "mean_visibility_mean",
        ]
    )
    return tuple(names)


SHOULDER_TABULAR_FEATURE_NAMES: Tuple[str, ...] = _build_tabular_names()


@dataclass(frozen=True)
class FrameShoulderFeatures:
    """Extracted frame-level normalized bilateral shoulder-press features."""

    features: np.ndarray
    left_elbow_angle: float
    right_elbow_angle: float
    left_shoulder_abduction: float
    right_shoulder_abduction: float
    torso_inclination: float
    shoulder_tilt_deg: float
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


def extract_frame_shoulder_features(
    pose_result: PoseDetectionResult,
    min_visibility: float = DEFAULT_SHOULDER_MIN_VISIBILITY,
) -> Optional[FrameShoulderFeatures]:
    """Extract normalized 18-feature front-view shoulder-press vector for one frame."""
    if not pose_result.detected:
        return None

    required_names = (
        "LEFT_SHOULDER",
        "RIGHT_SHOULDER",
        "LEFT_ELBOW",
        "RIGHT_ELBOW",
        "LEFT_WRIST",
        "RIGHT_WRIST",
    )
    pts: Dict[str, PoseLandmarkPoint] = {}
    for name in required_names:
        pt = pose_result.get_landmark(name)
        if not is_landmark_usable(pt, min_visibility):
            return None
        assert pt is not None
        pts[name] = pt

    width = float(max(pose_result.frame_width, 1))
    height = float(max(pose_result.frame_height, 1))

    ls = pts["LEFT_SHOULDER"]
    rs = pts["RIGHT_SHOULDER"]
    le = pts["LEFT_ELBOW"]
    re = pts["RIGHT_ELBOW"]
    lw = pts["LEFT_WRIST"]
    rw = pts["RIGHT_WRIST"]

    # Optional hips allow full-body and upper-body desk framing simultaneously.
    lh = pose_result.get_landmark("LEFT_HIP")
    rh = pose_result.get_landmark("RIGHT_HIP")
    hips_usable = is_landmark_usable(lh, min_visibility * 0.75) and is_landmark_usable(
        rh, min_visibility * 0.75
    )

    sh_width = math.hypot((ls.x - rs.x) * width, (ls.y - rs.y) * height)
    if hips_usable and lh is not None and rh is not None:
        mid_sh = PoseLandmarkPoint(
            name="MID_SHOULDER",
            index=-1,
            x=0.5 * (ls.x + rs.x),
            y=0.5 * (ls.y + rs.y),
            z=0.0,
            visibility=min(ls.visibility, rs.visibility),
            presence=1.0,
            pixel_x=0,
            pixel_y=0,
            is_visible=True,
        )
        mid_hip = PoseLandmarkPoint(
            name="MID_HIP",
            index=-2,
            x=0.5 * (lh.x + rh.x),
            y=0.5 * (lh.y + rh.y),
            z=0.0,
            visibility=min(lh.visibility, rh.visibility),
            presence=1.0,
            pixel_x=0,
            pixel_y=0,
            is_visible=True,
        )
        torso_h = math.hypot((mid_sh.x - mid_hip.x) * width, (mid_sh.y - mid_hip.y) * height)
        torso_inc = calculate_vertical_inclination(mid_hip, mid_sh, int(width), int(height), 0.0)
        if torso_inc is None:
            return None
        vis_values = [pt.visibility for pt in pts.values()] + [lh.visibility, rh.visibility]
    else:
        # Desk-framing fallback: synthesize vertical hip anchors below each shoulder.
        torso_h = max(sh_width * 1.45, 1.0)
        lh = PoseLandmarkPoint(
            name="LEFT_HIP_EST",
            index=-1,
            x=ls.x,
            y=ls.y + (torso_h / height),
            z=0.0,
            visibility=ls.visibility,
            presence=1.0,
            pixel_x=0,
            pixel_y=0,
            is_visible=True,
        )
        rh = PoseLandmarkPoint(
            name="RIGHT_HIP_EST",
            index=-2,
            x=rs.x,
            y=rs.y + (torso_h / height),
            z=0.0,
            visibility=rs.visibility,
            presence=1.0,
            pixel_x=0,
            pixel_y=0,
            is_visible=True,
        )
        torso_inc = 0.0
        vis_values = [pt.visibility for pt in pts.values()]

    scale = max(sh_width, torso_h, _SCALE_EPSILON)
    shoulder_hip_ratio = sh_width / max(torso_h, _SCALE_EPSILON)

    l_elb = calculate_angle(ls, le, lw, int(width), int(height), min_visibility)
    r_elb = calculate_angle(rs, re, rw, int(width), int(height), min_visibility)
    l_abd = calculate_angle(lh, ls, le, int(width), int(height), 0.0)
    r_abd = calculate_angle(rh, rs, re, int(width), int(height), 0.0)
    if l_elb is None or r_elb is None or l_abd is None or r_abd is None:
        return None

    sh_dx = (ls.x - rs.x) * width
    sh_dy = (ls.y - rs.y) * height
    # Keep shoulder tilt relative to horizontal independent of camera L/R orientation.
    if sh_dx < 0:
        sh_dx, sh_dy = -sh_dx, -sh_dy
    shoulder_tilt = math.degrees(math.atan2(sh_dy, max(abs(sh_dx), _SCALE_EPSILON)))

    mean_vis = float(sum(vis_values) / len(vis_values))
    features = np.array(
        [
            l_elb,
            r_elb,
            0.5 * (l_elb + r_elb),
            abs(l_elb - r_elb),
            l_abd,
            r_abd,
            0.5 * (l_abd + r_abd),
            abs(l_abd - r_abd),
            ((ls.y - lw.y) * height) / scale,
            ((rs.y - rw.y) * height) / scale,
            ((ls.y - le.y) * height) / scale,
            ((rs.y - re.y) * height) / scale,
            ((lw.x - ls.x) * width) / scale,
            ((rs.x - rw.x) * width) / scale,
            torso_inc,
            abs(shoulder_tilt),
            shoulder_hip_ratio,
            mean_vis,
        ],
        dtype=np.float32,
    )
    if not np.all(np.isfinite(features)):
        return None

    return FrameShoulderFeatures(
        features=features,
        left_elbow_angle=l_elb,
        right_elbow_angle=r_elb,
        left_shoulder_abduction=l_abd,
        right_shoulder_abduction=r_abd,
        torso_inclination=torso_inc,
        shoulder_tilt_deg=abs(shoulder_tilt),
        mean_visibility=mean_vis,
        timestamp_ms=pose_result.timestamp_ms,
    )


def resample_shoulder_sequence(
    frames: np.ndarray,
    target_length: int = SHOULDER_SEQUENCE_LENGTH,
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


def extract_shoulder_tabular_features(sequence: np.ndarray, duration_sec: float) -> np.ndarray:
    """Compute fixed-length cycle summary features from a (T, 18) shoulder sequence."""
    seq = np.asarray(sequence, dtype=np.float64)
    if seq.ndim != 2 or seq.shape[0] < 2 or seq.shape[1] != len(SHOULDER_SEQ_FEATURE_NAMES):
        raise ValueError(f"Expected (T, {len(SHOULDER_SEQ_FEATURE_NAMES)}) sequence array.")

    dur = max(float(duration_sec), 1e-3)
    dt = dur / float(max(seq.shape[0] - 1, 1))
    peak_idx = int(np.argmax(seq[:, 6]))  # Peak overhead shoulder abduction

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
    concentric_fraction = float(peak_idx) / float(max(seq.shape[0] - 1, 1))
    vis_col = seq[:, 17]
    feats.extend([dur, concentric_fraction, float(np.min(vis_col)), float(np.mean(vis_col))])
    return np.asarray(feats, dtype=np.float32)
