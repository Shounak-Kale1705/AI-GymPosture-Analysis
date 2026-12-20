"""Webcam capture module for real-time video input."""

from __future__ import annotations

import sys
from typing import Optional, Tuple

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the webcam cannot be initialized or accessed."""


class Camera:
    """Manages webcam initialization, frame capture, and resource cleanup."""

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None,
        fps: Optional[int] = None,
        backend: Optional[int] = None,
    ) -> None:
        """Configure webcam parameters without opening the device immediately.

        Args:
            camera_index: OpenCV camera device index (defaults to 0).
            frame_width: Optional requested frame width in pixels.
            frame_height: Optional requested frame height in pixels.
            fps: Optional requested capture frame rate.
            backend: Optional OpenCV capture backend constant (e.g. cv2.CAP_DSHOW).
        """
        if camera_index < 0:
            raise ValueError(f"camera_index must be non-negative, got {camera_index}.")

        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps
        self.backend = backend
        self._capture: Optional[cv2.VideoCapture] = None

    def open_camera(self) -> None:
        """Open the webcam and apply any requested capture properties.

        Raises:
            CameraError: If the webcam cannot be opened.
        """
        if self.is_opened():
            return

        capture = self._create_capture()
        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"Unable to open webcam at index {self.camera_index}. "
                "Verify that a camera is connected and not in use by another application."
            )

        self._apply_capture_properties(capture)
        self._capture = capture

    def _create_capture(self) -> cv2.VideoCapture:
        """Create an OpenCV VideoCapture instance with Windows fallback if needed."""
        if self.backend is not None:
            return cv2.VideoCapture(self.camera_index, self.backend)

        capture = cv2.VideoCapture(self.camera_index)
        if not capture.isOpened() and sys.platform.startswith("win"):
            capture.release()
            capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        return capture

    def _apply_capture_properties(self, capture: cv2.VideoCapture) -> None:
        """Apply optional width, height, and FPS settings to an open capture."""
        if self.frame_width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.frame_width))
        if self.frame_height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.frame_height))
        if self.fps is not None:
            capture.set(cv2.CAP_PROP_FPS, float(self.fps))

    def is_opened(self) -> bool:
        """Return True if the webcam capture device is currently open."""
        return self._capture is not None and self._capture.isOpened()

    def read_frame(self) -> Optional[np.ndarray]:
        """Capture a single BGR frame from the webcam.

        Returns:
            A BGR image array when capture succeeds, or None if reading the frame fails.

        Raises:
            CameraError: If called before the camera is opened.
        """
        if not self.is_opened() or self._capture is None:
            raise CameraError("Webcam is not opened. Call open_camera() before reading frames.")

        success, frame = self._capture.read()
        if not success or frame is None or frame.size == 0:
            return None
        return frame

    def get_frame_dimensions(self) -> Tuple[int, int]:
        """Return the active (width, height) reported by the webcam."""
        if not self.is_opened() or self._capture is None:
            raise CameraError("Webcam is not opened.")

        width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width, height

    def release_camera(self) -> None:
        """Release the webcam device and reset internal capture state."""
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None

    def __enter__(self) -> Camera:
        self.open_camera()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.release_camera()
