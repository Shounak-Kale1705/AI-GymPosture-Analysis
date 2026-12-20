"""Reusable geometric joint angle calculation utilities."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np


Point2D = Tuple[float, float]
LandmarkLike = Union[Sequence[float], np.ndarray, Any]

_VECTOR_NORM_EPSILON = 1e-9


def extract_point_2d(
    landmark: Optional[LandmarkLike],
    frame_width: Optional[int] = None,
    frame_height: Optional[int] = None,
    min_visibility: Optional[float] = None,
) -> Optional[Point2D]:
    """Extract a finite 2D (x, y) coordinate pair from a tuple, array, or landmark object.

    When a MediaPipe-style landmark object with normalized coordinates (x, y) is
    provided alongside positive frame dimensions, coordinates are scaled to pixel
    space so angles remain invariant to the camera aspect ratio.
    """
    if landmark is None:
        return None

    if hasattr(landmark, "x") and hasattr(landmark, "y"):
        if min_visibility is not None:
            visibility = getattr(landmark, "visibility", None)
            if visibility is None or not math.isfinite(visibility) or visibility < min_visibility:
                return None

        raw_x = float(landmark.x)
        raw_y = float(landmark.y)
        if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
            return None

        if frame_width is not None and frame_height is not None and frame_width > 0 and frame_height > 0:
            return raw_x * float(frame_width), raw_y * float(frame_height)
        return raw_x, raw_y

    try:
        if len(landmark) < 2:  # type: ignore[arg-type]
            return None
        raw_x = float(landmark[0])  # type: ignore[index]
        raw_y = float(landmark[1])  # type: ignore[index]
    except (TypeError, ValueError, IndexError):
        return None

    if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
        return None
    return raw_x, raw_y


def calculate_angle(
    point_a: Optional[LandmarkLike],
    point_b: Optional[LandmarkLike],
    point_c: Optional[LandmarkLike],
    frame_width: Optional[int] = None,
    frame_height: Optional[int] = None,
    min_visibility: Optional[float] = None,
) -> Optional[float]:
    """Calculate the interior angle at vertex B formed by segments BA and BC in degrees.

    Uses:
        cos(theta) = ((A - B) . (C - B)) / (|A - B| * |C - B|)
        theta = acos(clamp(cos(theta), -1, 1)) * 180 / pi

    Returns:
        Angle in degrees within [0.0, 180.0], or None if any landmark is missing,
        invalid, insufficiently visible, or produces a zero-length vector.
    """
    coord_a = extract_point_2d(point_a, frame_width, frame_height, min_visibility)
    coord_b = extract_point_2d(point_b, frame_width, frame_height, min_visibility)
    coord_c = extract_point_2d(point_c, frame_width, frame_height, min_visibility)

    if coord_a is None or coord_b is None or coord_c is None:
        return None

    vec_ba = np.array([coord_a[0] - coord_b[0], coord_a[1] - coord_b[1]], dtype=np.float64)
    vec_bc = np.array([coord_c[0] - coord_b[0], coord_c[1] - coord_b[1]], dtype=np.float64)

    norm_ba = float(np.linalg.norm(vec_ba))
    norm_bc = float(np.linalg.norm(vec_bc))
    if norm_ba <= _VECTOR_NORM_EPSILON or norm_bc <= _VECTOR_NORM_EPSILON:
        return None

    dot_product = float(np.dot(vec_ba, vec_bc))
    cos_theta = dot_product / (norm_ba * norm_bc)
    cos_theta_clamped = max(-1.0, min(1.0, cos_theta))

    angle_radians = math.acos(cos_theta_clamped)
    return angle_radians * 180.0 / math.pi


def calculate_vertical_inclination(
    point_bottom: Optional[LandmarkLike],
    point_top: Optional[LandmarkLike],
    frame_width: Optional[int] = None,
    frame_height: Optional[int] = None,
    min_visibility: Optional[float] = None,
) -> Optional[float]:
    """Calculate deviation angle (degrees) of segment bottom->top from straight vertical up.

    In image coordinates, the y-axis points downward, so straight up from
    ``point_bottom`` is (bottom_x, bottom_y - 1.0). Returns 0.0 when upright,
    increasing symmetrically whether leaning left or right.
    """
    bottom_xy = extract_point_2d(point_bottom, frame_width, frame_height, min_visibility)
    top_xy = extract_point_2d(point_top, frame_width, frame_height, min_visibility)
    if bottom_xy is None or top_xy is None:
        return None

    vertical_reference = (bottom_xy[0], bottom_xy[1] - 1.0)
    return calculate_angle(top_xy, bottom_xy, vertical_reference)
