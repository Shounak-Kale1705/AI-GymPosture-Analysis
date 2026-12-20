"""Shared Bicep Curl landmark extraction, normalization, and feature engineering.

Used identically by offline Fitness-7 preprocessing/training and real-time webcam
inference in posture_analysis.py so training and inference pipelines match.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from angle_calculation import calculate_angle, calculate_vertical_inclination
from pose_estimation import PoseDetectionResult, PoseLandmarkPoint


BICEP_SEQUENCE_LENGTH = 64
DEFAULT_BICEP_MIN_VISIBILITY = 0.4
_SCALE_EPSILON = 1e-6

REQUIRED_BICEP_LANDMARKS: Tuple[str, ...] = (
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_HIP",
    "RIGHT_HIP",
)

BICEP_SEQ_FEATURE_NAMES: Tuple[str, ...] = (
    "left_elbow_angle",
    "right_elbow_angle",
    "left_upper_arm_angle",
    "right_upper_arm_angle",
    "left_elbow_dx_norm",
    "left_elbow_dy_norm",
    "right_elbow_dx_norm",
    "right_elbow_dy_norm",
    "left_shoulder_y_norm",
    "right_shoulder_y_norm",
    "shoulder_tilt_deg",
    "torso_inclination",
    "torso_lateral_lean_norm",
    "torso_z_lean",
    "left_arm_vis",
    "right_arm_vis",
    "shoulder_width_norm",
    "mean_visibility",
)

_TABULAR_BASE_COLS: Tuple[Tuple[str, int], ...] = tuple(
    (name, idx) for idx, name in enumerate(BICEP_SEQ_FEATURE_NAMES[:14])
)

_VELOCITY_COLS: Tuple[Tuple[str, int], ...] = (
    ("left_elbow_angle", 0),
    ("right_elbow_angle", 1),
    ("left_upper_arm_angle", 2),
    ("right_upper_arm_angle", 3),
    ("torso_inclination", 11),
)


def _build_tabular_names() -> Tuple[str, ...]:
    names: List[str] = []
    for col_name, _ in _TABULAR_BASE_COLS:
        names.extend(
            [
                f"{col_name}_min",
                f"{col_name}_max",
                f"{col_name}_mean",
                f"{col_name}_std",
                f"{col_name}_range",
            ]
        )
    for col_name, _ in _VELOCITY_COLS:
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
            "elbow_rom_asymmetry",
            "min_elbow_rom",
            "max_elbow_rom",
            "left_arm_vis_mean",
            "right_arm_vis_mean",
            "mean_visibility_min",
            "mean_visibility_mean",
        ]
    )
    return tuple(names)


BICEP_TABULAR_FEATURE_NAMES: Tuple[str, ...] = _build_tabular_names()


@dataclass(frozen=True)
class ArmCurlMetrics:
    """Single-arm geometric measurements extracted for independent arm tracking."""

    side: str
    elbow_angle: float
    upper_arm_angle: float
    elbow_dx_norm: float
    shoulder_elevation_norm: float
    torso_inclination: float
    arm_visibility: float
    timestamp_ms: int


@dataclass(frozen=True)
class FrameBicepFeatures:
    """Complete bilateral normalized frame features for ML classification."""

    features: np.ndarray
    left_elbow_angle: float
    right_elbow_angle: float
    left_upper_arm_angle: float
    right_upper_arm_angle: float
    torso_inclination: float
    shoulder_tilt_deg: float
    mean_visibility: float
    timestamp_ms: int


def is_landmark_usable(
    point: Optional[PoseLandmarkPoint],
    min_visibility: float = DEFAULT_BICEP_MIN_VISIBILITY,
) -> bool:
    """Check finite in-frame coordinates and visibility threshold."""
    if point is None:
        return False
    coords_ok = (
        math.isfinite(point.x)
        and math.isfinite(point.y)
        and -0.1 <= point.x <= 1.1
        and -0.1 <= point.y <= 1.1
    )
    return coords_ok and point.visibility >= min_visibility


def _get_torso_frame(
    pose_result: PoseDetectionResult,
    min_visibility: float,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float, float, float, float, Dict[str, PoseLandmarkPoint]]]:
    """Compute mid-hip, mid-shoulder, body scale, and torso angles when torso landmarks are visible."""
    if not pose_result.detected or pose_result.frame_width <= 0 or pose_result.frame_height <= 0:
        return None

    torso_names = ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP")
    pts: Dict[str, PoseLandmarkPoint] = {}
    for name in torso_names:
        pt = pose_result.get_landmark(name)
        if not is_landmark_usable(pt, min_visibility):
            return None
        assert pt is not None
        pts[name] = pt

    w = float(pose_result.frame_width)
    h = float(pose_result.frame_height)
    ls = (pts["LEFT_SHOULDER"].x * w, pts["LEFT_SHOULDER"].y * h)
    rs = (pts["RIGHT_SHOULDER"].x * w, pts["RIGHT_SHOULDER"].y * h)
    lh = (pts["LEFT_HIP"].x * w, pts["LEFT_HIP"].y * h)
    rh = (pts["RIGHT_HIP"].x * w, pts["RIGHT_HIP"].y * h)

    mid_shoulder = ((ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5)
    mid_hip = ((lh[0] + rh[0]) * 0.5, (lh[1] + rh[1]) * 0.5)
    shoulder_width = math.hypot(rs[0] - ls[0], rs[1] - ls[1])
    torso_height = math.hypot(mid_shoulder[0] - mid_hip[0], mid_shoulder[1] - mid_hip[1])
    body_scale = max(shoulder_width, torso_height)
    if body_scale <= _SCALE_EPSILON:
        return None

    torso_incl = calculate_vertical_inclination(mid_hip, mid_shoulder)
    if torso_incl is None:
        return None

    # Tilt from horizontal between left and right shoulders.
    dx_sh = abs(rs[0] - ls[0])
    dy_sh = abs(rs[1] - ls[1])
    shoulder_tilt = math.degrees(math.atan2(dy_sh, max(dx_sh, _SCALE_EPSILON)))
    return mid_hip, mid_shoulder, body_scale, torso_incl, shoulder_tilt, shoulder_width, pts


def extract_arm_curl_metrics(
    pose_result: PoseDetectionResult,
    side: str,
    min_visibility: float = DEFAULT_BICEP_MIN_VISIBILITY,
) -> Optional[ArmCurlMetrics]:
    """Extract independent metrics for 'LEFT' or 'RIGHT' arm when shoulder/elbow/wrist are visible.

    If hips are occluded or below a desktop webcam frame, falls back gracefully to vertical
    upper-arm reference so elbow flexion/extension and curl repetition counting still operate.
    """
    if not pose_result.detected or pose_result.frame_width <= 0 or pose_result.frame_height <= 0:
        return None

    shoulder = pose_result.get_landmark(f"{side}_SHOULDER")
    elbow = pose_result.get_landmark(f"{side}_ELBOW")
    wrist = pose_result.get_landmark(f"{side}_WRIST")
    if not (
        is_landmark_usable(shoulder, min_visibility)
        and is_landmark_usable(elbow, min_visibility)
        and is_landmark_usable(wrist, min_visibility)
    ):
        return None
    assert shoulder is not None and elbow is not None and wrist is not None

    w, h = pose_result.frame_width, pose_result.frame_height
    elbow_angle = calculate_angle(shoulder, elbow, wrist, w, h, min_visibility)
    if elbow_angle is None:
        return None

    hip = pose_result.get_landmark(f"{side}_HIP")
    hip_usable = is_landmark_usable(hip, min_visibility)
    sh_px = (shoulder.x * float(w), shoulder.y * float(h))
    el_px = (elbow.x * float(w), elbow.y * float(h))

    if hip_usable and hip is not None:
        upper_arm_angle = calculate_angle(hip, shoulder, elbow, w, h, min_visibility)
        torso_info = _get_torso_frame(pose_result, min_visibility)
        if torso_info is not None:
            mid_hip, _, body_scale, torso_incl, _, _, _ = torso_info
            shoulder_elev_norm = (mid_hip[1] - sh_px[1]) / body_scale
        else:
            hp_px = (hip.x * float(w), hip.y * float(h))
            body_scale = math.hypot(sh_px[0] - hp_px[0], sh_px[1] - hp_px[1])
            if body_scale <= _SCALE_EPSILON:
                return None
            torso_incl_opt = calculate_vertical_inclination(hip, shoulder, w, h, min_visibility)
            if torso_incl_opt is None:
                return None
            torso_incl = torso_incl_opt
            shoulder_elev_norm = (hp_px[1] - sh_px[1]) / body_scale
    else:
        # Upper-body-only webcam view: measure upper-arm deviation from downward vertical.
        down_ref = (sh_px[0], sh_px[1] + 100.0)
        upper_arm_angle = calculate_angle(down_ref, sh_px, el_px)
        other_side = "RIGHT" if side == "LEFT" else "LEFT"
        other_sh = pose_result.get_landmark(f"{other_side}_SHOULDER")
        upper_len = math.hypot(el_px[0] - sh_px[0], el_px[1] - sh_px[1])
        if is_landmark_usable(other_sh, min_visibility) and other_sh is not None:
            osh_px = (other_sh.x * float(w), other_sh.y * float(h))
            sh_width = math.hypot(osh_px[0] - sh_px[0], osh_px[1] - sh_px[1])
            body_scale = max(sh_width, upper_len)
        else:
            body_scale = upper_len
        if body_scale <= _SCALE_EPSILON:
            return None
        torso_incl = 0.0
        shoulder_elev_norm = -sh_px[1] / body_scale

    if upper_arm_angle is None:
        return None

    elbow_dx_norm = ((elbow.x - shoulder.x) * float(w)) / body_scale
    arm_vis = (shoulder.visibility + elbow.visibility + wrist.visibility) / 3.0

    return ArmCurlMetrics(
        side=side,
        elbow_angle=elbow_angle,
        upper_arm_angle=upper_arm_angle,
        elbow_dx_norm=elbow_dx_norm,
        shoulder_elevation_norm=shoulder_elev_norm,
        torso_inclination=torso_incl,
        arm_visibility=arm_vis,
        timestamp_ms=pose_result.timestamp_ms,
    )


def extract_frame_bicep_features(
    pose_result: PoseDetectionResult,
    min_visibility: float = DEFAULT_BICEP_MIN_VISIBILITY,
) -> Optional[FrameBicepFeatures]:
    """Extract the 18-element normalized bilateral bicep curl feature vector for one frame."""
    torso_info = _get_torso_frame(pose_result, min_visibility)
    if torso_info is None:
        return None
    mid_hip, mid_shoulder, body_scale, torso_incl, shoulder_tilt, shoulder_width, torso_pts = torso_info

    arm_pts: Dict[str, PoseLandmarkPoint] = {}
    for name in ("LEFT_ELBOW", "LEFT_WRIST", "RIGHT_ELBOW", "RIGHT_WRIST"):
        pt = pose_result.get_landmark(name)
        if not is_landmark_usable(pt, min_visibility):
            return None
        assert pt is not None
        arm_pts[name] = pt

    w, h = pose_result.frame_width, pose_result.frame_height
    ls, rs = torso_pts["LEFT_SHOULDER"], torso_pts["RIGHT_SHOULDER"]
    lh, rh = torso_pts["LEFT_HIP"], torso_pts["RIGHT_HIP"]
    le, lw = arm_pts["LEFT_ELBOW"], arm_pts["LEFT_WRIST"]
    re, rw = arm_pts["RIGHT_ELBOW"], arm_pts["RIGHT_WRIST"]

    l_elbow_ang = calculate_angle(ls, le, lw, w, h, min_visibility)
    r_elbow_ang = calculate_angle(rs, re, rw, w, h, min_visibility)
    l_upper_ang = calculate_angle(lh, ls, le, w, h, min_visibility)
    r_upper_ang = calculate_angle(rh, rs, re, w, h, min_visibility)
    if None in (l_elbow_ang, r_elbow_ang, l_upper_ang, r_upper_ang):
        return None
    assert (
        l_elbow_ang is not None
        and r_elbow_ang is not None
        and l_upper_ang is not None
        and r_upper_ang is not None
    )

    wf, hf = float(w), float(h)
    l_el_dx = ((le.x - ls.x) * wf) / body_scale
    l_el_dy = ((le.y - ls.y) * hf) / body_scale
    r_el_dx = ((re.x - rs.x) * wf) / body_scale
    r_el_dy = ((re.y - rs.y) * hf) / body_scale

    l_sh_y_norm = (mid_hip[1] - (ls.y * hf)) / body_scale
    r_sh_y_norm = (mid_hip[1] - (rs.y * hf)) / body_scale
    torso_lat_norm = (mid_shoulder[0] - mid_hip[0]) / body_scale
    mid_sh_z = (ls.z + rs.z) * 0.5
    mid_hp_z = (lh.z + rh.z) * 0.5
    torso_z_lean = mid_sh_z - mid_hp_z

    l_arm_vis = (ls.visibility + le.visibility + lw.visibility) / 3.0
    r_arm_vis = (rs.visibility + re.visibility + rw.visibility) / 3.0
    all_pts = (ls, rs, le, re, lw, rw, lh, rh)
    mean_vis = sum(pt.visibility for pt in all_pts) / float(len(all_pts))
    sh_w_norm = shoulder_width / body_scale

    vec = np.array(
        [
            l_elbow_ang,
            r_elbow_ang,
            l_upper_ang,
            r_upper_ang,
            l_el_dx,
            l_el_dy,
            r_el_dx,
            r_el_dy,
            l_sh_y_norm,
            r_sh_y_norm,
            shoulder_tilt,
            torso_incl,
            torso_lat_norm,
            torso_z_lean,
            l_arm_vis,
            r_arm_vis,
            sh_w_norm,
            mean_vis,
        ],
        dtype=np.float32,
    )
    if not np.all(np.isfinite(vec)):
        return None

    return FrameBicepFeatures(
        features=vec,
        left_elbow_angle=l_elbow_ang,
        right_elbow_angle=r_elbow_ang,
        left_upper_arm_angle=l_upper_ang,
        right_upper_arm_angle=r_upper_ang,
        torso_inclination=torso_incl,
        shoulder_tilt_deg=shoulder_tilt,
        mean_visibility=mean_vis,
        timestamp_ms=pose_result.timestamp_ms,
    )


def resample_bicep_sequence(
    frames: np.ndarray,
    target_length: int = BICEP_SEQUENCE_LENGTH,
) -> np.ndarray:
    """Chronologically resample a (N, F) bicep curl feature sequence to (target_length, F)."""
    if frames.ndim != 2 or frames.shape[0] < 2:
        raise ValueError(f"Expected 2D sequence with >= 2 frames, got {frames.shape}.")
    num_frames, num_features = frames.shape
    if num_frames == target_length:
        return frames.astype(np.float32, copy=True)

    src_x = np.linspace(0.0, 1.0, num_frames, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, target_length, dtype=np.float64)
    out = np.empty((target_length, num_features), dtype=np.float32)
    for col in range(num_features):
        out[:, col] = np.interp(dst_x, src_x, frames[:, col]).astype(np.float32)
    return out


def extract_bicep_tabular_features(
    sequence: np.ndarray,
    duration_sec: float,
) -> np.ndarray:
    """Compute video/sequence-level temporal summary features for Random Forest."""
    if sequence.ndim != 2 or sequence.shape[0] < 2 or sequence.shape[1] != len(BICEP_SEQ_FEATURE_NAMES):
        raise ValueError(
            f"Expected sequence of shape (T>=2, {len(BICEP_SEQ_FEATURE_NAMES)}), got {sequence.shape}."
        )

    t_steps = sequence.shape[0]
    dt = max(float(duration_sec), 0.1) / max(t_steps - 1, 1)

    values: List[float] = []
    for _, col_idx in _TABULAR_BASE_COLS:
        col = sequence[:, col_idx].astype(np.float64)
        cmin, cmax = float(np.min(col)), float(np.max(col))
        values.extend([cmin, cmax, float(np.mean(col)), float(np.std(col)), cmax - cmin])

    for _, col_idx in _VELOCITY_COLS:
        vel = np.diff(sequence[:, col_idx].astype(np.float64)) / dt
        values.extend([float(np.max(np.abs(vel))), float(np.mean(np.abs(vel))), float(np.std(vel))])

    l_rom = float(np.max(sequence[:, 0]) - np.min(sequence[:, 0]))
    r_rom = float(np.max(sequence[:, 1]) - np.min(sequence[:, 1]))
    values.extend(
        [
            float(duration_sec),
            abs(l_rom - r_rom),
            min(l_rom, r_rom),
            max(l_rom, r_rom),
            float(np.mean(sequence[:, 14])),
            float(np.mean(sequence[:, 15])),
            float(np.min(sequence[:, 17])),
            float(np.mean(sequence[:, 17])),
        ]
    )

    arr = np.array(values, dtype=np.float32)
    if arr.shape[0] != len(BICEP_TABULAR_FEATURE_NAMES):
        raise AssertionError("Mismatch between extracted feature vector and BICEP_TABULAR_FEATURE_NAMES.")
    return arr
