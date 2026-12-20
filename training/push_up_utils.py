"""Shared Push-Up landmark extraction, normalization, and sequence feature helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from angle_calculation import calculate_angle, calculate_vertical_inclination
from pose_estimation import PoseDetectionResult, PoseLandmarkPoint


PUSHUP_SEQUENCE_LENGTH = 32
DEFAULT_PUSHUP_MIN_VISIBILITY = 0.4
_SCALE_EPSILON = 1e-6

PUSHUP_SEQ_FEATURE_NAMES: Tuple[str, ...] = (
    "elbow_angle",
    "body_alignment_angle",
    "body_inclination",
    "torso_inclination",
    "upper_arm_angle",
    "hip_sag_norm",
    "shoulder_height_norm",
    "hip_height_norm",
    "shoulder_dx_norm",
    "elbow_dx_norm",
    "elbow_dy_norm",
    "hip_dx_norm",
    "ankle_dx_norm",
    "mean_visibility",
)

_SUMMARY_BASE_INDICES: Tuple[Tuple[str, int], ...] = (
    ("elbow_angle", 0),
    ("body_alignment_angle", 1),
    ("body_inclination", 2),
    ("torso_inclination", 3),
    ("upper_arm_angle", 4),
    ("hip_sag_norm", 5),
    ("shoulder_height_norm", 6),
    ("hip_height_norm", 7),
)

_VELOCITY_BASE_INDICES: Tuple[Tuple[str, int], ...] = (
    ("elbow_angle", 0),
    ("body_alignment_angle", 1),
    ("hip_sag_norm", 5),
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


PUSHUP_TABULAR_FEATURE_NAMES: Tuple[str, ...] = _build_tabular_names()


@dataclass(frozen=True)
class FramePushUpFeatures:
    """Extracted frame-level normalized push-up features."""

    features: np.ndarray
    active_side: str
    elbow_angle: float
    body_alignment_angle: float
    body_inclination: float
    hip_sag_norm: float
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


def select_best_pushup_side(
    pose_result: PoseDetectionResult,
    min_visibility: float = DEFAULT_PUSHUP_MIN_VISIBILITY,
    preferred_side: Optional[str] = None,
) -> Optional[Tuple[str, Dict[str, PoseLandmarkPoint], float]]:
    if not pose_result.detected:
        return None
    candidates = []
    for side in ("LEFT", "RIGHT"):
        pts: Dict[str, PoseLandmarkPoint] = {}
        ok = True
        for suffix in ("SHOULDER", "ELBOW", "WRIST", "HIP", "ANKLE"):
            pt = pose_result.get_landmark(f"{side}_{suffix}")
            if not _is_usable(pt, min_visibility):
                ok = False
                break
            assert pt is not None
            pts[suffix] = pt
        if not ok:
            continue
        avg_vis = sum(pt.visibility for pt in pts.values()) / len(pts)
        tie = 0.02 if side == preferred_side else 0.0
        candidates.append((avg_vis + tie, avg_vis, side, pts))
    if not candidates:
        return None
    _, best_avg_vis, best_side, best_pts = max(candidates, key=lambda x: x[0])
    return best_side, best_pts, best_avg_vis


def extract_frame_pushup_features(
    pose_result: PoseDetectionResult,
    min_visibility: float = DEFAULT_PUSHUP_MIN_VISIBILITY,
    preferred_side: Optional[str] = None,
) -> Optional[FramePushUpFeatures]:
    """Compute the 14-element normalized push-up feature vector for one PoseDetectionResult."""
    selection = select_best_pushup_side(
        pose_result,
        min_visibility=min_visibility,
        preferred_side=preferred_side,
    )
    if selection is None:
        return None

    side, pts, mean_vis = selection
    w, h = pose_result.frame_width, pose_result.frame_height
    if w <= 0 or h <= 0:
        return None

    sh, el, wr, hp, ak = pts["SHOULDER"], pts["ELBOW"], pts["WRIST"], pts["HIP"], pts["ANKLE"]
    elbow_ang = calculate_angle(sh, el, wr, w, h, min_visibility)
    align_ang = calculate_angle(sh, hp, ak, w, h, min_visibility)
    body_incl = calculate_vertical_inclination(ak, sh, w, h, min_visibility)
    torso_incl = calculate_vertical_inclination(hp, sh, w, h, min_visibility)
    upper_arm_ang = calculate_angle(hp, sh, el, w, h, min_visibility)
    if None in (elbow_ang, align_ang, body_incl, torso_incl, upper_arm_ang):
        return None
    assert (
        elbow_ang is not None
        and align_ang is not None
        and body_incl is not None
        and torso_incl is not None
        and upper_arm_ang is not None
    )

    wf, hf = float(w), float(h)
    sh_px = (sh.x * wf, sh.y * hf)
    el_px = (el.x * wf, el.y * hf)
    wr_px = (wr.x * wf, wr.y * hf)
    hp_px = (hp.x * wf, hp.y * hf)
    ak_px = (ak.x * wf, ak.y * hf)

    body_scale = math.hypot(sh_px[0] - hp_px[0], sh_px[1] - hp_px[1]) + math.hypot(
        hp_px[0] - ak_px[0], hp_px[1] - ak_px[1]
    )
    if body_scale <= _SCALE_EPSILON:
        return None

    facing = 1.0 if sh_px[0] >= ak_px[0] else -1.0
    dx_sa = ak_px[0] - sh_px[0]
    if abs(dx_sa) > 2.0:
        t = (hp_px[0] - sh_px[0]) / dx_sa
        line_y = sh_px[1] + t * (ak_px[1] - sh_px[1])
        hip_sag_norm = (hp_px[1] - line_y) / body_scale
    else:
        hip_sag_norm = 0.0

    sh_h_norm = (wr_px[1] - sh_px[1]) / body_scale
    hp_h_norm = (wr_px[1] - hp_px[1]) / body_scale

    sh_dx_norm = ((sh_px[0] - wr_px[0]) * facing) / body_scale
    el_dx_norm = ((el_px[0] - wr_px[0]) * facing) / body_scale
    el_dy_norm = (el_px[1] - wr_px[1]) / body_scale
    hp_dx_norm = ((hp_px[0] - wr_px[0]) * facing) / body_scale
    ak_dx_norm = ((ak_px[0] - wr_px[0]) * facing) / body_scale

    vec = np.array(
        [
            elbow_ang,
            align_ang,
            body_incl,
            torso_incl,
            upper_arm_ang,
            hip_sag_norm,
            sh_h_norm,
            hp_h_norm,
            sh_dx_norm,
            el_dx_norm,
            el_dy_norm,
            hp_dx_norm,
            ak_dx_norm,
            mean_vis,
        ],
        dtype=np.float32,
    )
    if not np.all(np.isfinite(vec)):
        return None

    return FramePushUpFeatures(
        features=vec,
        active_side=side,
        elbow_angle=elbow_ang,
        body_alignment_angle=align_ang,
        body_inclination=body_incl,
        hip_sag_norm=hip_sag_norm,
        mean_visibility=mean_vis,
        timestamp_ms=pose_result.timestamp_ms,
    )


def resample_pushup_sequence(
    frames: np.ndarray,
    target_length: int = PUSHUP_SEQUENCE_LENGTH,
) -> np.ndarray:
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


def extract_pushup_tabular_features(
    sequence: np.ndarray,
    duration_sec: float,
) -> np.ndarray:
    if sequence.ndim != 2 or sequence.shape[0] < 2 or sequence.shape[1] != len(PUSHUP_SEQ_FEATURE_NAMES):
        raise ValueError(
            f"Expected sequence of shape (T>=2, {len(PUSHUP_SEQ_FEATURE_NAMES)}), got {sequence.shape}."
        )
    t_steps = sequence.shape[0]
    bottom_idx = int(np.argmin(sequence[:, 0]))
    dt = max(float(duration_sec), 0.1) / max(t_steps - 1, 1)

    values: List[float] = []
    for _, col_idx in _SUMMARY_BASE_INDICES:
        col = sequence[:, col_idx].astype(np.float64)
        cmin, cmax = float(np.min(col)), float(np.max(col))
        values.extend(
            [
                cmin,
                cmax,
                float(np.mean(col)),
                float(np.std(col)),
                cmax - cmin,
                float(col[bottom_idx]),
                float(col[0]),
                float(col[-1]),
            ]
        )

    for _, col_idx in _VELOCITY_BASE_INDICES:
        vel = np.diff(sequence[:, col_idx].astype(np.float64)) / dt
        values.extend([float(np.max(np.abs(vel))), float(np.mean(np.abs(vel))), float(np.std(vel))])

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
    if arr.shape[0] != len(PUSHUP_TABULAR_FEATURE_NAMES):
        raise AssertionError("Mismatch between extracted feature vector and PUSHUP_TABULAR_FEATURE_NAMES.")
    return arr
