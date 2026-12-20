"""Human pose estimation module using the MediaPipe Pose Landmarker Tasks API."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Dict, Optional, Sequence, Tuple, Union

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np


OFFICIAL_LITE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
DEFAULT_MODEL_RELATIVE_PATH = Path("models") / "pose_landmarker_lite.task"

POSE_CONNECTIONS: Tuple[Tuple[int, int], ...] = tuple(
    (connection.start, connection.end)
    for connection in vision.PoseLandmarksConnections.POSE_LANDMARKS
)

LANDMARK_NAMES: Tuple[str, ...] = tuple(
    vision.PoseLandmark(index).name for index in range(len(vision.PoseLandmark))
)


class PoseEstimationError(RuntimeError):
    """Raised when pose estimation setup or frame inference fails."""


@dataclass(frozen=True)
class PoseLandmarkPoint:
    """Normalized and pixel-space representation of a single body landmark."""

    index: int
    name: str
    x: float
    y: float
    z: float
    pixel_x: int
    pixel_y: int
    visibility: float
    presence: float
    is_visible: bool


@dataclass(frozen=True)
class PoseDetectionResult:
    """Structured output returned by PoseEstimator for a single frame."""

    detected: bool
    landmarks: Dict[str, PoseLandmarkPoint]
    landmarks_by_index: Tuple[PoseLandmarkPoint, ...]
    connections: Tuple[Tuple[int, int], ...]
    frame_width: int
    frame_height: int
    timestamp_ms: int

    def get_landmark(self, name: str) -> Optional[PoseLandmarkPoint]:
        """Return a landmark by MediaPipe name (e.g. 'LEFT_HIP') if detected."""
        return self.landmarks.get(name)

    def has_visible_landmarks(
        self,
        names: Sequence[str],
        min_visibility: Optional[float] = None,
    ) -> bool:
        """Return True if every named landmark is present and sufficiently visible."""
        for name in names:
            landmark = self.landmarks.get(name)
            if landmark is None:
                return False
            if min_visibility is not None:
                if landmark.visibility < min_visibility:
                    return False
            elif not landmark.is_visible:
                return False
        return True


def resolve_model_path(model_path: Union[str, Path] = DEFAULT_MODEL_RELATIVE_PATH) -> Path:
    """Resolve a model path relative to the current directory or module root."""
    candidate = Path(model_path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return Path(__file__).resolve().parent / candidate


def validate_model_asset(model_path: Union[str, Path] = DEFAULT_MODEL_RELATIVE_PATH) -> Path:
    """Ensure the MediaPipe .task model asset exists and is non-empty.

    Raises:
        FileNotFoundError: With instructions and the official download URL if missing.
        PoseEstimationError: If the model file exists but is empty.
    """
    resolved = resolve_model_path(model_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"MediaPipe Pose Landmarker model asset not found at '{model_path}'.\n"
            "The .task bundle contains the pretrained pose detection and 33-point landmark "
            "regression models required by the MediaPipe Pose Landmarker Tasks API.\n"
            f"Official download source: {OFFICIAL_LITE_MODEL_URL}\n"
            "Please ask for permission before downloading, then save the file to "
            f"'{DEFAULT_MODEL_RELATIVE_PATH.as_posix()}'."
        )

    if resolved.stat().st_size == 0:
        raise PoseEstimationError(
            f"MediaPipe Pose Landmarker model asset at '{resolved}' is empty (0 bytes)."
        )
    return resolved


class PoseEstimator:
    """Wrapper around MediaPipe PoseLandmarker configured for real-time VIDEO mode."""

    def __init__(
        self,
        model_path: Union[str, Path] = DEFAULT_MODEL_RELATIVE_PATH,
        min_pose_detection_confidence: float = 0.45,
        min_pose_presence_confidence: float = 0.45,
        min_tracking_confidence: float = 0.45,
        min_landmark_visibility: float = 0.4,
    ) -> None:
        """Initialize the MediaPipe PoseLandmarker once for repeated frame inference."""
        self.model_path = validate_model_asset(model_path)
        self.min_landmark_visibility = min_landmark_visibility
        self._last_timestamp_ms = -1

        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_pose_presence_confidence=min_pose_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker: Optional[vision.PoseLandmarker] = (
            vision.PoseLandmarker.create_from_options(options)
        )

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> PoseDetectionResult:
        """Detect body pose landmarks on a single BGR OpenCV video frame.

        Args:
            frame_bgr: OpenCV BGR image array of shape (height, width, 3).
            timestamp_ms: Optional monotonically increasing timestamp in milliseconds.

        Returns:
            A PoseDetectionResult containing extracted landmarks and visibility flags.
        """
        if self._landmarker is None:
            raise PoseEstimationError("PoseEstimator has been closed.")
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise PoseEstimationError("Expected a valid 3-channel BGR image frame.")

        height, width = frame_bgr.shape[:2]
        if height <= 0 or width <= 0:
            raise PoseEstimationError("Input frame has invalid non-positive dimensions.")

        resolved_ts = self._next_monotonic_timestamp_ms(timestamp_ms)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if not frame_rgb.flags["C_CONTIGUOUS"]:
            frame_rgb = np.ascontiguousarray(frame_rgb)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        raw_result = self._landmarker.detect_for_video(mp_image, resolved_ts)

        if not raw_result.pose_landmarks:
            return PoseDetectionResult(
                detected=False,
                landmarks={},
                landmarks_by_index=(),
                connections=POSE_CONNECTIONS,
                frame_width=width,
                frame_height=height,
                timestamp_ms=resolved_ts,
            )

        raw_landmarks = raw_result.pose_landmarks[0]
        points_by_index = []
        points_by_name: Dict[str, PoseLandmarkPoint] = {}

        for index, raw_lm in enumerate(raw_landmarks):
            name = (
                LANDMARK_NAMES[index]
                if index < len(LANDMARK_NAMES)
                else f"LANDMARK_{index}"
            )
            x = float(raw_lm.x)
            y = float(raw_lm.y)
            z = float(raw_lm.z)
            visibility = (
                float(raw_lm.visibility)
                if raw_lm.visibility is not None and math.isfinite(raw_lm.visibility)
                else 0.0
            )
            presence = (
                float(raw_lm.presence)
                if raw_lm.presence is not None and math.isfinite(raw_lm.presence)
                else 0.0
            )

            coords_finite = math.isfinite(x) and math.isfinite(y) and math.isfinite(z)
            in_frame = -0.1 <= x <= 1.1 and -0.1 <= y <= 1.1
            is_visible = (
                coords_finite
                and in_frame
                and visibility >= self.min_landmark_visibility
            )

            pixel_x = int(round(x * width)) if math.isfinite(x) else -1
            pixel_y = int(round(y * height)) if math.isfinite(y) else -1

            point = PoseLandmarkPoint(
                index=index,
                name=name,
                x=x,
                y=y,
                z=z,
                pixel_x=pixel_x,
                pixel_y=pixel_y,
                visibility=visibility,
                presence=presence,
                is_visible=is_visible,
            )
            points_by_index.append(point)
            points_by_name[name] = point

        return PoseDetectionResult(
            detected=True,
            landmarks=points_by_name,
            landmarks_by_index=tuple(points_by_index),
            connections=POSE_CONNECTIONS,
            frame_width=width,
            frame_height=height,
            timestamp_ms=resolved_ts,
        )

    def _next_monotonic_timestamp_ms(self, timestamp_ms: Optional[int]) -> int:
        """Guarantee strictly increasing millisecond timestamps for VIDEO mode."""
        candidate = (
            int(time.monotonic() * 1000) if timestamp_ms is None else int(timestamp_ms)
        )
        if candidate <= self._last_timestamp_ms:
            candidate = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate
        return candidate

    def close(self) -> None:
        """Release the underlying MediaPipe PoseLandmarker resources."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            finally:
                self._landmarker = None

    def __enter__(self) -> PoseEstimator:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


def _draw_preview_skeleton(frame: np.ndarray, pose_result: PoseDetectionResult) -> None:
    """Draw skeleton connections and visible landmarks onto a frame for initial testing."""
    if not pose_result.detected:
        cv2.putText(
            frame,
            "No person detected - step into frame",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )
        return

    landmarks = pose_result.landmarks_by_index
    for start_idx, end_idx in pose_result.connections:
        if start_idx >= len(landmarks) or end_idx >= len(landmarks):
            continue
        start_pt = landmarks[start_idx]
        end_pt = landmarks[end_idx]
        if start_pt.is_visible and end_pt.is_visible:
            cv2.line(
                frame,
                (start_pt.pixel_x, start_pt.pixel_y),
                (end_pt.pixel_x, end_pt.pixel_y),
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    visible_count = 0
    for pt in landmarks:
        if pt.is_visible:
            visible_count += 1
            cv2.circle(frame, (pt.pixel_x, pt.pixel_y), 4, (0, 255, 255), -1, cv2.LINE_AA)

    cv2.putText(
        frame,
        f"Pose detected | Visible landmarks: {visible_count}/{len(landmarks)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def _run_webcam_pose_preview() -> None:
    """Run an interactive webcam + pose landmark preview for Step 2 verification."""
    from camera import Camera, CameraError

    window_name = "Pose Estimation Preview (Press 'q' or ESC to quit)"
    try:
        with Camera(camera_index=0) as cam, PoseEstimator() as estimator:
            while True:
                frame = cam.read_frame()
                if frame is None:
                    continue

                pose_result = estimator.detect(frame)
                _draw_preview_skeleton(frame, pose_result)
                cv2.putText(
                    frame,
                    "Press 'q' or ESC to exit",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(window_name, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    except (CameraError, FileNotFoundError, PoseEstimationError) as exc:
        print(f"Error: {exc}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    _run_webcam_pose_preview()
