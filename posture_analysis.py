"""Modular exercise posture analysis logic for squats, bicep curls, and push-ups."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np

from angle_calculation import calculate_angle, calculate_vertical_inclination
from pose_estimation import PoseDetectionResult, PoseLandmarkPoint
from training.bicep_curl_utils import (
    BICEP_SEQ_FEATURE_NAMES,
    BICEP_SEQUENCE_LENGTH,
    BICEP_TABULAR_FEATURE_NAMES,
    extract_arm_curl_metrics,
    extract_bicep_tabular_features,
    extract_frame_bicep_features,
    resample_bicep_sequence,
)
from training.inference_utils import (
    SEQUENCE_FEATURE_NAMES,
    SEQUENCE_LENGTH,
    TABULAR_FEATURE_NAMES,
    extract_frame_squat_features,
    extract_tabular_features,
    resample_sequence,
)
from training.push_up_utils import (
    PUSHUP_SEQ_FEATURE_NAMES,
    PUSHUP_SEQUENCE_LENGTH,
    PUSHUP_TABULAR_FEATURE_NAMES,
    extract_frame_pushup_features,
    extract_pushup_tabular_features,
    resample_pushup_sequence,
)
from training.shoulder_utils import (
    SHOULDER_SEQ_FEATURE_NAMES,
    SHOULDER_SEQUENCE_LENGTH,
    SHOULDER_TABULAR_FEATURE_NAMES,
    extract_frame_shoulder_features,
    extract_shoulder_tabular_features,
    resample_shoulder_sequence,
)
from training.abs_utils import (
    ABS_SEQ_FEATURE_NAMES,
    ABS_SEQUENCE_LENGTH,
    ABS_TABULAR_FEATURE_NAMES,
    extract_abs_tabular_features,
    extract_frame_abs_features,
    resample_abs_sequence,
)


DEFAULT_SQUAT_CLASSIFIER_PATH = Path("models") / "squat_form_classifier.joblib"
DEFAULT_BICEP_CURL_MODEL_PATH = Path("models") / "bicep_curl_gru.pth"
DEFAULT_PUSHUP_MODEL_PATH = Path("models") / "push_up_gru.pth"
DEFAULT_SHOULDER_MODEL_PATH = Path("models") / "shoulder_form_classifier.joblib"
DEFAULT_ABS_MODEL_PATH = Path("models") / "abs_gru.pth"


class PostureStatus(str, Enum):
    """High-level posture classification states."""

    CORRECT = "CORRECT"
    INCORRECT = "INCORRECT"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class SquatThresholds:
    """Configurable heuristic thresholds for side-view squat assessment.

    Note:
        These defaults are adjustable prototype heuristic values intended for
        real-time side-view camera feedback, not universal medical or clinical
        biomechanical standards.
    """

    min_landmark_visibility: float = 0.4
    smoothing_window: int = 3
    standing_knee_angle_min: float = 152.0
    descent_knee_angle_max: float = 142.0
    target_squat_depth_knee_angle_max: float = 115.0
    ascent_reversal_hysteresis_deg: float = 10.0
    min_hip_angle_deg: float = 25.0
    max_torso_inclination_deg: float = 65.0
    min_error_persistence_frames: int = 3
    reset_after_uncertain_frames: int = 10

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_landmark_visibility <= 1.0:
            raise ValueError("min_landmark_visibility must be between 0.0 and 1.0.")
        if self.smoothing_window < 1:
            raise ValueError("smoothing_window must be at least 1.")
        if self.min_error_persistence_frames < 1:
            raise ValueError("min_error_persistence_frames must be at least 1.")
        if self.target_squat_depth_knee_angle_max >= self.descent_knee_angle_max:
            raise ValueError(
                "target_squat_depth_knee_angle_max must be smaller than descent_knee_angle_max."
            )


@dataclass(frozen=True)
class BicepCurlThresholds:
    """Configurable heuristic thresholds calibrated on Fitness-7 front-view bicep curls.

    Note:
        These defaults are adjustable prototype heuristic values intended for
        real-time camera feedback, not universal medical or clinical standards.
    """

    min_landmark_visibility: float = 0.4
    smoothing_window: int = 3
    extended_elbow_angle_min: float = 140.0
    curl_start_elbow_angle_max: float = 130.0
    target_peak_elbow_angle_max: float = 70.0
    lowering_reversal_hysteresis_deg: float = 10.0
    max_upper_arm_angle_deg: float = 55.0
    max_upper_arm_swing_range_deg: float = 30.0
    max_torso_swing_deg: float = 15.0
    max_shoulder_elevation_delta: float = 0.12
    min_error_persistence_frames: int = 3
    reset_after_uncertain_frames: int = 10

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_landmark_visibility <= 1.0:
            raise ValueError("min_landmark_visibility must be between 0.0 and 1.0.")
        if self.smoothing_window < 1:
            raise ValueError("smoothing_window must be at least 1.")
        if self.min_error_persistence_frames < 1:
            raise ValueError("min_error_persistence_frames must be at least 1.")
        if self.target_peak_elbow_angle_max >= self.curl_start_elbow_angle_max:
            raise ValueError(
                "target_peak_elbow_angle_max must be smaller than curl_start_elbow_angle_max."
            )


@dataclass(frozen=True)
class PushUpThresholds:
    """Configurable heuristic thresholds for side-view push-up assessment.

    Note:
        These defaults are adjustable prototype heuristic values intended for
        real-time side-view camera feedback, not universal medical or clinical
        biomechanical standards.
    """

    min_landmark_visibility: float = 0.4
    smoothing_window: int = 3
    top_elbow_angle_min: float = 155.0
    descent_elbow_angle_max: float = 145.0
    target_bottom_elbow_angle_max: float = 95.0
    ascent_reversal_hysteresis_deg: float = 10.0
    min_body_alignment_angle_deg: float = 155.0
    min_body_horizontal_inclination_deg: float = 50.0
    min_error_persistence_frames: int = 3
    reset_after_uncertain_frames: int = 10

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_landmark_visibility <= 1.0:
            raise ValueError("min_landmark_visibility must be between 0.0 and 1.0.")
        if self.smoothing_window < 1:
            raise ValueError("smoothing_window must be at least 1.")
        if self.min_error_persistence_frames < 1:
            raise ValueError("min_error_persistence_frames must be at least 1.")
        if self.target_bottom_elbow_angle_max >= self.descent_elbow_angle_max:
            raise ValueError(
                "target_bottom_elbow_angle_max must be smaller than descent_elbow_angle_max."
            )


@dataclass(frozen=True)
class PostureAssessment:
    """Frame-level posture evaluation output consumed by repetition counting and UI."""

    posture_correct: bool
    posture_status: PostureStatus
    knee_angle: Optional[float] = None
    hip_angle: Optional[float] = None
    torso_angle: Optional[float] = None
    detected_form_issue: Optional[str] = None
    active_side: Optional[str] = None
    depth_reached: bool = False
    landmarks_reliable: bool = False
    side_visibility_score: float = 0.0
    elbow_angle: Optional[float] = None
    upper_arm_angle: Optional[float] = None
    body_alignment_angle: Optional[float] = None
    primary_angle: Optional[float] = None
    secondary_angle: Optional[float] = None
    angle_labels: Tuple[Tuple[str, Optional[float]], ...] = ()
    analysis_mode: str = "RULE_BASED_FALLBACK"
    cycle_form_status: Optional[PostureStatus] = None
    model_confidence: Optional[float] = None
    left_elbow_angle: Optional[float] = None
    right_elbow_angle: Optional[float] = None
    left_upper_arm_angle: Optional[float] = None
    right_upper_arm_angle: Optional[float] = None
    left_arm_valid: bool = False
    right_arm_valid: bool = False


class ExerciseFormAnalyzer(ABC):
    """Abstract interface for rule-based or future ML-based exercise form analyzers."""

    @abstractmethod
    def analyze(self, pose_result: PoseDetectionResult) -> PostureAssessment:
        """Analyze pose landmarks for a single frame and return form assessment."""

    @abstractmethod
    def reset(self) -> None:
        """Reset any multi-frame temporal buffers and assessment state."""


class _BaseSideAnalyzer(ExerciseFormAnalyzer):
    """Shared side-selection, visibility checking, and error-persistence helpers."""

    _SIDE_LANDMARK_SUFFIXES: Tuple[str, ...] = ()

    def __init__(
        self,
        min_landmark_visibility: float,
        min_error_persistence_frames: int,
        reset_after_uncertain_frames: int,
    ) -> None:
        self._min_landmark_visibility = min_landmark_visibility
        self._min_error_persistence_frames = min_error_persistence_frames
        self._reset_after_uncertain_frames = reset_after_uncertain_frames

        self._active_side: Optional[str] = None
        self._uncertain_streak: int = 0
        self._error_streak: int = 0
        self._confirmed_issue: Optional[str] = None

    def _select_side_landmarks(
        self,
        pose_result: PoseDetectionResult,
        suffixes: Sequence[str],
    ) -> Optional[Tuple[str, Dict[str, PoseLandmarkPoint], float]]:
        """Select LEFT or RIGHT landmark chain with highest visibility reliability."""
        candidates = []
        min_vis = self._min_landmark_visibility

        for side_name in ("LEFT", "RIGHT"):
            points: Dict[str, PoseLandmarkPoint] = {}
            missing_or_unusable = False
            for suffix in suffixes:
                pt = pose_result.get_landmark(f"{side_name}_{suffix}")
                if pt is None or not self._is_landmark_usable(pt, min_vis):
                    missing_or_unusable = True
                    break
                points[suffix] = pt

            if missing_or_unusable:
                continue

            avg_visibility = sum(pt.visibility for pt in points.values()) / len(points)
            tie_breaker = 0.02 if side_name == self._active_side else 0.0
            candidates.append((avg_visibility + tie_breaker, avg_visibility, side_name, points))

        if not candidates:
            return None

        _, best_avg_vis, best_side, best_points = max(candidates, key=lambda item: item[0])
        return best_side, best_points, best_avg_vis

    @staticmethod
    def _is_landmark_usable(point: PoseLandmarkPoint, min_visibility: float) -> bool:
        """Check finite in-frame coordinates and sufficient visibility confidence."""
        coords_valid = (
            math.isfinite(point.x)
            and math.isfinite(point.y)
            and -0.1 <= point.x <= 1.1
            and -0.1 <= point.y <= 1.1
        )
        return coords_valid and point.visibility >= min_visibility

    def _update_error_persistence(self, raw_issue: Optional[str]) -> Optional[str]:
        """Require an error to persist across consecutive frames before confirming."""
        if raw_issue is not None:
            self._error_streak += 1
            if self._error_streak >= self._min_error_persistence_frames:
                self._confirmed_issue = raw_issue
        else:
            self._reset_error_state()
        return self._confirmed_issue

    def _reset_error_state(self) -> None:
        self._error_streak = 0
        self._confirmed_issue = None


class SquatPostureAnalyzer(_BaseSideAnalyzer):
    """Side-view squat analyzer supporting trained ML form classification with rule fallback."""

    _SIDE_LANDMARK_SUFFIXES: Tuple[str, ...] = ("SHOULDER", "HIP", "KNEE", "ANKLE")

    def __init__(
        self,
        thresholds: Optional[SquatThresholds] = None,
        model_path: Optional[Union[str, Path]] = DEFAULT_SQUAT_CLASSIFIER_PATH,
        use_trained_model: bool = True,
    ) -> None:
        """Initialize analyzer state, loading the trained squat classifier when available."""
        self.thresholds = thresholds or SquatThresholds()
        super().__init__(
            min_landmark_visibility=self.thresholds.min_landmark_visibility,
            min_error_persistence_frames=self.thresholds.min_error_persistence_frames,
            reset_after_uncertain_frames=self.thresholds.reset_after_uncertain_frames,
        )
        window = self.thresholds.smoothing_window
        self._knee_history: Deque[float] = deque(maxlen=window)
        self._hip_history: Deque[float] = deque(maxlen=window)
        self._torso_history: Deque[float] = deque(maxlen=window)

        self._in_squat_attempt: bool = False
        self._min_knee_in_attempt: Optional[float] = None
        self._attempt_depth_reached: bool = False

        # Trained model state + active cycle sequence buffer
        self._classifier_pipeline: Any = None
        self._decision_threshold: float = 0.5
        self.is_using_trained_model: bool = False
        self.analysis_mode: str = "RULE_BASED_FALLBACK"
        self.model_load_status: str = "Rule-based mode active"
        if use_trained_model and model_path is not None:
            self._load_trained_classifier(model_path)

        self._last_standing_sample: Optional[Tuple[np.ndarray, int]] = None
        self._cycle_frames: List[np.ndarray] = []
        self._cycle_timestamps_ms: List[int] = []
        self._ml_feedback_remaining_frames: int = 0
        self._last_ml_confidence: Optional[float] = None

    def _load_trained_classifier(self, model_path: Union[str, Path]) -> None:
        """Load trained scikit-learn pipeline safely; fall back to rules on failure."""
        candidate = Path(model_path)
        if not candidate.is_absolute() and not candidate.exists():
            candidate = Path(__file__).resolve().parent / candidate

        if not candidate.is_file():
            self.model_load_status = (
                f"Trained model not found at '{model_path}'; using rule-based fallback."
            )
            return

        try:
            artifact = joblib.load(candidate)
            pipeline = artifact.get("pipeline") if isinstance(artifact, dict) else artifact
            saved_features = artifact.get("feature_names") if isinstance(artifact, dict) else None
            if pipeline is None or not hasattr(pipeline, "predict"):
                raise ValueError("Loaded artifact does not contain a valid classifier pipeline.")
            if saved_features is not None and list(saved_features) != list(TABULAR_FEATURE_NAMES):
                raise ValueError("Saved classifier feature ordering does not match inference_utils.")

            self._classifier_pipeline = pipeline
            self._decision_threshold = float(artifact.get("decision_threshold", 0.5)) if isinstance(artifact, dict) else 0.5
            self.is_using_trained_model = True
            self.analysis_mode = "TRAINED_MODEL"
            self.model_load_status = f"Loaded trained model from '{candidate.name}'."
        except Exception as exc:
            self._classifier_pipeline = None
            self.is_using_trained_model = False
            self.analysis_mode = "RULE_BASED_FALLBACK"
            self.model_load_status = (
                f"Failed to load trained model ({exc}); using rule-based fallback."
            )

    def classify_sequence(
        self,
        sequence_frames: Sequence[np.ndarray] | np.ndarray,
        duration_sec: float = 1.5,
    ) -> Tuple[PostureStatus, Optional[float]]:
        """Classify a chronological sequence of (N, 14) normalized squat frames.

        Returns (UNCERTAIN, None) for missing/invalid/low-visibility sequences or when
        no trained model is loaded.
        """
        if not self.is_using_trained_model or self._classifier_pipeline is None:
            return PostureStatus.UNCERTAIN, None

        try:
            arr = np.asarray(sequence_frames, dtype=np.float32)
        except (TypeError, ValueError):
            return PostureStatus.UNCERTAIN, None

        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != len(SEQUENCE_FEATURE_NAMES):
            return PostureStatus.UNCERTAIN, None
        if not np.all(np.isfinite(arr)):
            return PostureStatus.UNCERTAIN, None

        vis_col = arr[:, 13]
        if (
            float(np.mean(vis_col)) < self.thresholds.min_landmark_visibility
            or float(np.min(vis_col)) < (self.thresholds.min_landmark_visibility * 0.5)
        ):
            return PostureStatus.UNCERTAIN, None

        resampled = resample_sequence(arr, target_length=SEQUENCE_LENGTH)
        tabular = extract_tabular_features(resampled, duration_sec=max(float(duration_sec), 0.1))
        if not np.all(np.isfinite(tabular)):
            return PostureStatus.UNCERTAIN, None

        x_input = tabular.reshape(1, -1).astype(np.float64)
        if hasattr(self._classifier_pipeline, "predict_proba"):
            probs = self._classifier_pipeline.predict_proba(x_input)[0]
            prob_correct = float(probs[1]) if len(probs) >= 2 else float(probs[0])
            status = (
                PostureStatus.CORRECT
                if prob_correct >= self._decision_threshold
                else PostureStatus.INCORRECT
            )
            return status, prob_correct

        pred = int(self._classifier_pipeline.predict(x_input)[0])
        return (PostureStatus.CORRECT if pred == 1 else PostureStatus.INCORRECT), None

    def reset(self) -> None:
        """Clear smoothing buffers, error persistence counters, and squat depth tracking."""
        self._clear_smoothing_buffers()
        self._active_side = None
        self._uncertain_streak = 0
        self._reset_error_state()
        self._reset_attempt_state()
        self._last_standing_sample = None
        self._ml_feedback_remaining_frames = 0
        self._last_ml_confidence = None

    def analyze(self, pose_result: PoseDetectionResult) -> PostureAssessment:
        """Assess side-view squat posture from extracted MediaPipe pose landmarks."""
        if not pose_result.detected:
            return self._handle_uncertain_frame()

        frame_feats = extract_frame_squat_features(
            pose_result,
            min_visibility=self.thresholds.min_landmark_visibility,
            preferred_side=self._active_side,
        )
        if frame_feats is None:
            return self._handle_uncertain_frame()

        side_name = frame_feats.active_side
        visibility_score = frame_feats.mean_visibility
        self._uncertain_streak = 0

        if self._active_side is not None and self._active_side != side_name:
            self._clear_smoothing_buffers()
        self._active_side = side_name

        self._knee_history.append(frame_feats.knee_angle)
        self._hip_history.append(frame_feats.hip_angle)
        self._torso_history.append(frame_feats.torso_inclination)

        smoothed_knee = sum(self._knee_history) / len(self._knee_history)
        smoothed_hip = sum(self._hip_history) / len(self._hip_history)
        smoothed_torso = sum(self._torso_history) / len(self._torso_history)

        cycle_form_status: Optional[PostureStatus] = None
        cycle_conf: Optional[float] = self._last_ml_confidence

        was_in_attempt = self._in_squat_attempt
        was_depth_reached = self._attempt_depth_reached

        at_standing_pose = (
            smoothed_knee >= self.thresholds.standing_knee_angle_min
            and smoothed_hip >= 120.0
        )

        if at_standing_pose:
            if was_in_attempt and was_depth_reached and self.is_using_trained_model:
                self._cycle_frames.append(frame_feats.features)
                self._cycle_timestamps_ms.append(frame_feats.timestamp_ms)
                duration_sec = (
                    max(
                        float(self._cycle_timestamps_ms[-1] - self._cycle_timestamps_ms[0]) / 1000.0,
                        len(self._cycle_frames) / 15.0,
                    )
                    if len(self._cycle_timestamps_ms) >= 2
                    else 1.0
                )
                raw_ml_status, cycle_conf = self.classify_sequence(
                    self._cycle_frames, duration_sec=duration_sec
                )
                self._last_ml_confidence = cycle_conf
                if raw_ml_status == PostureStatus.INCORRECT and (
                    cycle_conf is None or cycle_conf < 0.25
                ):
                    cycle_form_status = PostureStatus.INCORRECT
                    self._ml_feedback_remaining_frames = 20
                else:
                    cycle_form_status = (
                        PostureStatus.UNCERTAIN
                        if raw_ml_status == PostureStatus.UNCERTAIN
                        else PostureStatus.CORRECT
                    )
                    self._ml_feedback_remaining_frames = 0

            self._last_standing_sample = (frame_feats.features, frame_feats.timestamp_ms)
            self._reset_attempt_state()
            shallow_reversal = False
        else:
            shallow_reversal = self._update_depth_tracking(smoothed_knee)
            if self._in_squat_attempt or smoothed_knee < self.thresholds.standing_knee_angle_min:
                if not self._cycle_frames and self._last_standing_sample is not None:
                    self._cycle_frames.append(self._last_standing_sample[0])
                    self._cycle_timestamps_ms.append(self._last_standing_sample[1])
                self._cycle_frames.append(frame_feats.features)
                self._cycle_timestamps_ms.append(frame_feats.timestamp_ms)
                if len(self._cycle_frames) > 240:
                    self._cycle_frames = self._cycle_frames[-240:]
                    self._cycle_timestamps_ms = self._cycle_timestamps_ms[-240:]
                self._ml_feedback_remaining_frames = 0

        angle_labels = (
            ("Knee", smoothed_knee),
            ("Hip", smoothed_hip),
            ("Torso", smoothed_torso),
        )

        raw_issue = self._evaluate_form_rules(
            hip_angle=smoothed_hip,
            torso_angle=smoothed_torso,
            shallow_reversal=shallow_reversal,
        )
        confirmed_issue = self._update_error_persistence(raw_issue)

        if confirmed_issue is not None:
            status = PostureStatus.INCORRECT
        elif self.is_using_trained_model and self._ml_feedback_remaining_frames > 0:
            self._ml_feedback_remaining_frames -= 1
            status = PostureStatus.INCORRECT
            confirmed_issue = "Trained model detected incorrect squat form"
        else:
            status = PostureStatus.CORRECT

        return PostureAssessment(
            posture_correct=(status == PostureStatus.CORRECT),
            posture_status=status,
            knee_angle=smoothed_knee,
            hip_angle=smoothed_hip,
            torso_angle=smoothed_torso,
            detected_form_issue=confirmed_issue,
            active_side=side_name,
            depth_reached=(was_depth_reached if cycle_form_status is not None else self._attempt_depth_reached),
            landmarks_reliable=True,
            side_visibility_score=visibility_score,
            primary_angle=smoothed_knee,
            secondary_angle=smoothed_hip,
            angle_labels=angle_labels,
            analysis_mode=self.analysis_mode,
            cycle_form_status=cycle_form_status,
            model_confidence=cycle_conf,
        )

    def _update_depth_tracking(self, knee_angle: float) -> bool:
        """Track squat descent/ascent depth and detect shallow ascent reversals."""
        if knee_angle >= self.thresholds.standing_knee_angle_min:
            self._reset_attempt_state()
            return False

        if knee_angle <= self.thresholds.descent_knee_angle_max:
            self._in_squat_attempt = True

        if not self._in_squat_attempt:
            return False

        if self._min_knee_in_attempt is None or knee_angle < self._min_knee_in_attempt:
            self._min_knee_in_attempt = knee_angle

        if knee_angle <= self.thresholds.target_squat_depth_knee_angle_max:
            self._attempt_depth_reached = True

        if self._attempt_depth_reached or self._min_knee_in_attempt is None:
            return False

        return (
            knee_angle - self._min_knee_in_attempt
            >= self.thresholds.ascent_reversal_hysteresis_deg
        )

    def _evaluate_form_rules(
        self,
        hip_angle: float,
        torso_angle: float,
        shallow_reversal: bool,
    ) -> Optional[str]:
        """Evaluate side-view squat heuristics and return the primary issue."""
        if torso_angle > self.thresholds.max_torso_inclination_deg:
            return "Excessive forward torso lean"

        if hip_angle < self.thresholds.min_hip_angle_deg:
            return "Excessive hip collapse"

        if shallow_reversal:
            return "Insufficient squat depth"

        return None

    def _handle_uncertain_frame(self) -> PostureAssessment:
        """Handle missing person or low-visibility frames without marking INCORRECT."""
        self._uncertain_streak += 1
        if self._uncertain_streak >= self.thresholds.reset_after_uncertain_frames:
            self._clear_smoothing_buffers()
            self._reset_error_state()
            self._reset_attempt_state()
            self._active_side = None

        return PostureAssessment(
            posture_correct=False,
            posture_status=PostureStatus.UNCERTAIN,
            landmarks_reliable=False,
            angle_labels=(("Knee", None), ("Hip", None), ("Torso", None)),
            analysis_mode=self.analysis_mode,
        )

    def _clear_smoothing_buffers(self) -> None:
        self._knee_history.clear()
        self._hip_history.clear()
        self._torso_history.clear()

    def _reset_attempt_state(self) -> None:
        self._in_squat_attempt = False
        self._min_knee_in_attempt = None
        self._attempt_depth_reached = False
        self._cycle_frames.clear()
        self._cycle_timestamps_ms.clear()


class BicepCurlPostureAnalyzer(_BaseSideAnalyzer):
    """Dual-arm front/side bicep curl analyzer with trained GRU support and rule fallback."""

    _SIDE_LANDMARK_SUFFIXES: Tuple[str, ...] = ("SHOULDER", "ELBOW", "WRIST", "HIP")

    def __init__(
        self,
        thresholds: Optional[BicepCurlThresholds] = None,
        model_path: Optional[Union[str, Path]] = DEFAULT_BICEP_CURL_MODEL_PATH,
        use_trained_model: bool = True,
    ) -> None:
        """Initialize analyzer state, loading the trained bicep curl model if available."""
        self.thresholds = thresholds or BicepCurlThresholds()
        super().__init__(
            min_landmark_visibility=self.thresholds.min_landmark_visibility,
            min_error_persistence_frames=self.thresholds.min_error_persistence_frames,
            reset_after_uncertain_frames=self.thresholds.reset_after_uncertain_frames,
        )
        window = self.thresholds.smoothing_window
        self._elbow_histories: Dict[str, Deque[float]] = {
            "LEFT": deque(maxlen=window),
            "RIGHT": deque(maxlen=window),
        }
        self._upper_arm_histories: Dict[str, Deque[float]] = {
            "LEFT": deque(maxlen=window),
            "RIGHT": deque(maxlen=window),
        }
        self._shoulder_elev_histories: Dict[str, Deque[float]] = {
            "LEFT": deque(maxlen=window),
            "RIGHT": deque(maxlen=window),
        }
        self._torso_history: Deque[float] = deque(maxlen=window)

        self._arm_state: Dict[str, Dict[str, Any]] = {
            "LEFT": self._new_arm_state(),
            "RIGHT": self._new_arm_state(),
        }

        self._gru_model: Any = None
        self._gru_mean: Optional[np.ndarray] = None
        self._gru_std: Optional[np.ndarray] = None
        self._rf_pipeline: Any = None
        self._rf_threshold: float = 0.5
        self.is_using_trained_model: bool = False
        self.analysis_mode: str = "RULE_BASED_FALLBACK"
        self.model_load_status: str = "Rule-based mode active"
        if use_trained_model and model_path is not None:
            self._load_trained_model(model_path)

        self._sequence_buffer: Deque[np.ndarray] = deque(maxlen=BICEP_SEQUENCE_LENGTH)
        self._timestamp_buffer: Deque[int] = deque(maxlen=BICEP_SEQUENCE_LENGTH)
        self._last_ml_confidence: Optional[float] = None

    @staticmethod
    def _new_arm_state() -> Dict[str, Any]:
        return {
            "in_attempt": False,
            "min_elbow": None,
            "min_upper_arm": None,
            "max_upper_arm": None,
            "baseline_shoulder_elev": None,
            "peak_reached": False,
        }

    def _load_trained_model(self, model_path: Union[str, Path]) -> None:
        """Load trained PyTorch GRU (.pth) or Random Forest (.joblib) with safe fallback."""
        candidate = Path(model_path)
        if not candidate.is_absolute() and not candidate.exists():
            candidate = Path(__file__).resolve().parent / candidate

        if not candidate.is_file():
            self.model_load_status = (
                f"Trained Bicep Curl model not found at '{model_path}'; using rule-based fallback."
            )
            return

        try:
            if candidate.suffix.lower() == ".pth":
                import torch
                from training.train_bicep_curl_models import BicepCurlGRUClassifier

                ckpt = torch.load(candidate, map_location="cpu", weights_only=False)
                cfg = ckpt["model_config"]
                saved_feats = ckpt.get("feature_names")
                if saved_feats is not None and list(saved_feats) != list(BICEP_SEQ_FEATURE_NAMES):
                    raise ValueError("Saved GRU feature ordering mismatch.")
                model = BicepCurlGRUClassifier(
                    input_size=int(cfg["input_size"]),
                    hidden_size=int(cfg["hidden_size"]),
                    num_layers=int(cfg["num_layers"]),
                    dropout=float(cfg["dropout"]),
                    num_classes=int(cfg["num_classes"]),
                )
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                self._gru_model = model
                self._gru_mean = np.asarray(ckpt["seq_mean"], dtype=np.float32)
                self._gru_std = np.asarray(ckpt["seq_std"], dtype=np.float32)
                self.is_using_trained_model = True
                self.analysis_mode = "TRAINED_MODEL"
                self.model_load_status = f"Loaded trained GRU model from '{candidate.name}'."
                return

            artifact = joblib.load(candidate)
            pipeline = artifact.get("pipeline") if isinstance(artifact, dict) else artifact
            saved_feats = artifact.get("feature_names") if isinstance(artifact, dict) else None
            if pipeline is None or not hasattr(pipeline, "predict"):
                raise ValueError("Invalid classifier pipeline.")
            if saved_feats is not None and list(saved_feats) != list(BICEP_TABULAR_FEATURE_NAMES):
                raise ValueError("Saved RF feature ordering mismatch.")
            self._rf_pipeline = pipeline
            self._rf_threshold = float(artifact.get("decision_threshold", 0.5)) if isinstance(artifact, dict) else 0.5
            self.is_using_trained_model = True
            self.analysis_mode = "TRAINED_MODEL"
            self.model_load_status = f"Loaded trained RF model from '{candidate.name}'."
        except Exception as exc:
            self._gru_model = None
            self._rf_pipeline = None
            self.is_using_trained_model = False
            self.analysis_mode = "RULE_BASED_FALLBACK"
            self.model_load_status = (
                f"Failed to load Bicep Curl model ({exc}); using rule-based fallback."
            )

    def classify_sequence(
        self,
        sequence_frames: Sequence[np.ndarray] | np.ndarray,
        duration_sec: float = 4.0,
    ) -> Tuple[PostureStatus, Optional[float]]:
        """Classify a (N, 18) bilateral curl sequence using the loaded GRU or RF model."""
        if not self.is_using_trained_model:
            return PostureStatus.UNCERTAIN, None

        try:
            arr = np.asarray(sequence_frames, dtype=np.float32)
        except (TypeError, ValueError):
            return PostureStatus.UNCERTAIN, None

        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != len(BICEP_SEQ_FEATURE_NAMES):
            return PostureStatus.UNCERTAIN, None
        if not np.all(np.isfinite(arr)):
            return PostureStatus.UNCERTAIN, None

        vis_col = arr[:, 17]
        if (
            float(np.mean(vis_col)) < self.thresholds.min_landmark_visibility
            or float(np.min(vis_col)) < (self.thresholds.min_landmark_visibility * 0.5)
        ):
            return PostureStatus.UNCERTAIN, None

        resampled = resample_bicep_sequence(arr, target_length=BICEP_SEQUENCE_LENGTH)

        if self._gru_model is not None and self._gru_mean is not None and self._gru_std is not None:
            import torch

            x_norm = (resampled[None, :, :] - self._gru_mean) / self._gru_std
            with torch.no_grad():
                logits = self._gru_model(torch.tensor(x_norm, dtype=torch.float32))
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            prob_correct = float(probs[1])
            status = PostureStatus.CORRECT if prob_correct >= 0.5 else PostureStatus.INCORRECT
            return status, prob_correct

        if self._rf_pipeline is not None:
            tab = extract_bicep_tabular_features(arr, duration_sec=max(float(duration_sec), 0.1))
            if not np.all(np.isfinite(tab)):
                return PostureStatus.UNCERTAIN, None
            x_in = tab.reshape(1, -1).astype(np.float64)
            if hasattr(self._rf_pipeline, "predict_proba"):
                probs = self._rf_pipeline.predict_proba(x_in)[0]
                prob_correct = float(probs[1]) if len(probs) >= 2 else float(probs[0])
                status = (
                    PostureStatus.CORRECT
                    if prob_correct >= self._rf_threshold
                    else PostureStatus.INCORRECT
                )
                return status, prob_correct
            pred = int(self._rf_pipeline.predict(x_in)[0])
            return (PostureStatus.CORRECT if pred == 1 else PostureStatus.INCORRECT), None

        return PostureStatus.UNCERTAIN, None

    def reset(self) -> None:
        """Clear smoothing buffers, error persistence counters, and dual-arm ROM state."""
        self._clear_smoothing_buffers()
        self._active_side = None
        self._uncertain_streak = 0
        self._reset_error_state()
        self._arm_state = {
            "LEFT": self._new_arm_state(),
            "RIGHT": self._new_arm_state(),
        }
        self._sequence_buffer.clear()
        self._timestamp_buffer.clear()
        self._last_ml_confidence = None

    def analyze(self, pose_result: PoseDetectionResult) -> PostureAssessment:
        """Assess bilateral or single-arm bicep curl posture from MediaPipe landmarks."""
        if not pose_result.detected:
            return self._handle_uncertain_frame()

        min_vis = self.thresholds.min_landmark_visibility
        left_metrics = extract_arm_curl_metrics(pose_result, "LEFT", min_visibility=min_vis)
        right_metrics = extract_arm_curl_metrics(pose_result, "RIGHT", min_visibility=min_vis)
        if left_metrics is None and right_metrics is None:
            return self._handle_uncertain_frame()

        self._uncertain_streak = 0
        bilateral = extract_frame_bicep_features(pose_result, min_visibility=min_vis)
        if bilateral is not None:
            self._sequence_buffer.append(bilateral.features)
            self._timestamp_buffer.append(bilateral.timestamp_ms)

        smoothed_arms: Dict[str, Dict[str, float]] = {}
        torso_samples: List[float] = []
        vis_samples: List[float] = []
        any_incomplete_rev = False
        any_peak_reached = False
        cycle_completed_now = False
        max_swing = 0.0
        max_elev_delta = 0.0
        max_upper_arm = 0.0

        for side_name, metrics in (("LEFT", left_metrics), ("RIGHT", right_metrics)):
            if metrics is None:
                continue
            self._elbow_histories[side_name].append(metrics.elbow_angle)
            self._upper_arm_histories[side_name].append(metrics.upper_arm_angle)
            self._shoulder_elev_histories[side_name].append(metrics.shoulder_elevation_norm)
            torso_samples.append(metrics.torso_inclination)
            vis_samples.append(metrics.arm_visibility)

            s_elbow = sum(self._elbow_histories[side_name]) / len(self._elbow_histories[side_name])
            s_upper = sum(self._upper_arm_histories[side_name]) / len(self._upper_arm_histories[side_name])
            s_elev = sum(self._shoulder_elev_histories[side_name]) / len(self._shoulder_elev_histories[side_name])
            smoothed_arms[side_name] = {
                "elbow": s_elbow,
                "upper_arm": s_upper,
                "elev": s_elev,
            }

            was_in_attempt = self._arm_state[side_name]["in_attempt"]
            was_peak = self._arm_state[side_name]["peak_reached"]
            inc_rev, swing, elev_delta = self._update_arm_rom(side_name, s_elbow, s_upper, s_elev)
            if was_in_attempt and was_peak and s_elbow >= self.thresholds.extended_elbow_angle_min:
                cycle_completed_now = True
            any_incomplete_rev = any_incomplete_rev or inc_rev
            any_peak_reached = any_peak_reached or self._arm_state[side_name]["peak_reached"]
            max_swing = max(max_swing, swing)
            max_elev_delta = max(max_elev_delta, elev_delta)
            max_upper_arm = max(max_upper_arm, s_upper)

        self._torso_history.append(sum(torso_samples) / len(torso_samples))
        smoothed_torso = sum(self._torso_history) / len(self._torso_history)

        # Pick active curling arm (smaller elbow angle) for summary display
        if "LEFT" in smoothed_arms and "RIGHT" in smoothed_arms:
            display_side = (
                "LEFT"
                if smoothed_arms["LEFT"]["elbow"] <= smoothed_arms["RIGHT"]["elbow"]
                else "RIGHT"
            )
        elif "LEFT" in smoothed_arms:
            display_side = "LEFT"
        else:
            display_side = "RIGHT"
        self._active_side = display_side

        primary_elbow = smoothed_arms[display_side]["elbow"]
        primary_upper = smoothed_arms[display_side]["upper_arm"]

        raw_issue = self._evaluate_form_rules(
            upper_arm_angle=max_upper_arm,
            torso_angle=smoothed_torso,
            upper_arm_swing=max_swing,
            shoulder_elev_delta=max_elev_delta,
            incomplete_reversal=any_incomplete_rev,
        )
        confirmed_issue = self._update_error_persistence(raw_issue)

        cycle_form_status: Optional[PostureStatus] = None
        cycle_conf: Optional[float] = self._last_ml_confidence
        if cycle_completed_now and self.is_using_trained_model and len(self._sequence_buffer) >= 8:
            dur = (
                max(float(self._timestamp_buffer[-1] - self._timestamp_buffer[0]) / 1000.0, 1.0)
                if len(self._timestamp_buffer) >= 2
                else 2.0
            )
            # Video-level GRU serves as advisory diagnostic; do not override per-rep
            # biomechanical validation because rep-level labels are unverified.
            _, cycle_conf = self.classify_sequence(list(self._sequence_buffer), duration_sec=dur)
            self._last_ml_confidence = cycle_conf

        l_elbow = smoothed_arms["LEFT"]["elbow"] if "LEFT" in smoothed_arms else None
        r_elbow = smoothed_arms["RIGHT"]["elbow"] if "RIGHT" in smoothed_arms else None
        l_upper = smoothed_arms["LEFT"]["upper_arm"] if "LEFT" in smoothed_arms else None
        r_upper = smoothed_arms["RIGHT"]["upper_arm"] if "RIGHT" in smoothed_arms else None

        angle_labels = (
            ("L-Elb", l_elbow),
            ("R-Elb", r_elbow),
            ("Torso", smoothed_torso),
        )
        status = PostureStatus.INCORRECT if confirmed_issue is not None else PostureStatus.CORRECT
        return PostureAssessment(
            posture_correct=(status == PostureStatus.CORRECT),
            posture_status=status,
            torso_angle=smoothed_torso,
            detected_form_issue=confirmed_issue,
            active_side=display_side,
            depth_reached=any_peak_reached,
            landmarks_reliable=True,
            side_visibility_score=sum(vis_samples) / len(vis_samples),
            elbow_angle=primary_elbow,
            upper_arm_angle=primary_upper,
            primary_angle=primary_elbow,
            secondary_angle=primary_upper,
            angle_labels=angle_labels,
            analysis_mode=self.analysis_mode,
            cycle_form_status=cycle_form_status,
            model_confidence=cycle_conf,
            left_elbow_angle=l_elbow,
            right_elbow_angle=r_elbow,
            left_upper_arm_angle=l_upper,
            right_upper_arm_angle=r_upper,
            left_arm_valid=("LEFT" in smoothed_arms),
            right_arm_valid=("RIGHT" in smoothed_arms),
        )

    def _update_arm_rom(
        self,
        side: str,
        elbow_angle: float,
        upper_arm_angle: float,
        shoulder_elev: float,
    ) -> Tuple[bool, float, float]:
        """Track single-arm ROM, upper-arm swing, and shoulder elevation delta."""
        st = self._arm_state[side]
        if elbow_angle >= self.thresholds.extended_elbow_angle_min:
            st["in_attempt"] = False
            st["min_elbow"] = None
            st["min_upper_arm"] = None
            st["max_upper_arm"] = None
            st["peak_reached"] = False
            st["baseline_shoulder_elev"] = (
                shoulder_elev
                if st["baseline_shoulder_elev"] is None
                else (0.8 * st["baseline_shoulder_elev"] + 0.2 * shoulder_elev)
            )
            return False, 0.0, 0.0

        if elbow_angle <= self.thresholds.curl_start_elbow_angle_max:
            st["in_attempt"] = True
            if st["baseline_shoulder_elev"] is None:
                st["baseline_shoulder_elev"] = shoulder_elev

        if not st["in_attempt"]:
            return False, 0.0, 0.0

        if st["min_elbow"] is None or elbow_angle < st["min_elbow"]:
            st["min_elbow"] = elbow_angle
        if st["min_upper_arm"] is None or upper_arm_angle < st["min_upper_arm"]:
            st["min_upper_arm"] = upper_arm_angle
        if st["max_upper_arm"] is None or upper_arm_angle > st["max_upper_arm"]:
            st["max_upper_arm"] = upper_arm_angle

        swing = float(st["max_upper_arm"] - st["min_upper_arm"])
        elev_delta = (
            max(0.0, float(shoulder_elev - st["baseline_shoulder_elev"]))
            if st["baseline_shoulder_elev"] is not None
            else 0.0
        )

        if elbow_angle <= self.thresholds.target_peak_elbow_angle_max:
            st["peak_reached"] = True

        if st["peak_reached"] or st["min_elbow"] is None:
            return False, swing, elev_delta

        incomplete_rev = (
            elbow_angle - st["min_elbow"] >= self.thresholds.lowering_reversal_hysteresis_deg
        )
        return incomplete_rev, swing, elev_delta

    def _evaluate_form_rules(
        self,
        upper_arm_angle: float,
        torso_angle: float,
        upper_arm_swing: float,
        shoulder_elev_delta: float,
        incomplete_reversal: bool,
    ) -> Optional[str]:
        """Evaluate bicep curl form rules."""
        if (
            torso_angle > self.thresholds.max_torso_swing_deg
            or upper_arm_swing > self.thresholds.max_upper_arm_swing_range_deg
        ):
            return "Excessive shoulder swinging"

        if shoulder_elev_delta > self.thresholds.max_shoulder_elevation_delta:
            return "Excessive shoulder elevation"

        if upper_arm_angle > self.thresholds.max_upper_arm_angle_deg:
            return "Excessive upper-arm movement"

        if incomplete_reversal:
            return "Incomplete curl range of motion"

        return None

    def _handle_uncertain_frame(self) -> PostureAssessment:
        """Handle missing person or low-visibility frames without marking INCORRECT."""
        self._uncertain_streak += 1
        if self._uncertain_streak >= self.thresholds.reset_after_uncertain_frames:
            self._clear_smoothing_buffers()
            self._reset_error_state()
            self._arm_state = {
                "LEFT": self._new_arm_state(),
                "RIGHT": self._new_arm_state(),
            }
            self._active_side = None

        return PostureAssessment(
            posture_correct=False,
            posture_status=PostureStatus.UNCERTAIN,
            landmarks_reliable=False,
            angle_labels=(("L-Elb", None), ("R-Elb", None), ("Torso", None)),
            analysis_mode=self.analysis_mode,
        )

    def _clear_smoothing_buffers(self) -> None:
        for hist in self._elbow_histories.values():
            hist.clear()
        for hist in self._upper_arm_histories.values():
            hist.clear()
        for hist in self._shoulder_elev_histories.values():
            hist.clear()
        self._torso_history.clear()


class PushUpPostureAnalyzer(_BaseSideAnalyzer):
    """Side-view push-up analyzer with trained GRU/RF support and biomechanical fallback."""

    _SIDE_LANDMARK_SUFFIXES: Tuple[str, ...] = (
        "SHOULDER",
        "ELBOW",
        "WRIST",
        "HIP",
        "ANKLE",
    )

    def __init__(
        self,
        thresholds: Optional[PushUpThresholds] = None,
        model_path: Optional[Union[str, Path]] = DEFAULT_PUSHUP_MODEL_PATH,
        use_trained_model: bool = True,
    ) -> None:
        """Initialize analyzer state, loading the trained push-up model if available."""
        self.thresholds = thresholds or PushUpThresholds()
        super().__init__(
            min_landmark_visibility=self.thresholds.min_landmark_visibility,
            min_error_persistence_frames=self.thresholds.min_error_persistence_frames,
            reset_after_uncertain_frames=self.thresholds.reset_after_uncertain_frames,
        )
        window = self.thresholds.smoothing_window
        self._elbow_history: Deque[float] = deque(maxlen=window)
        self._alignment_history: Deque[float] = deque(maxlen=window)
        self._inclination_history: Deque[float] = deque(maxlen=window)

        self._in_pushup_attempt: bool = False
        self._min_elbow_in_attempt: Optional[float] = None
        self._attempt_depth_reached: bool = False

        self._gru_model: Any = None
        self._gru_mean: Optional[np.ndarray] = None
        self._gru_std: Optional[np.ndarray] = None
        self._rf_pipeline: Any = None
        self._rf_threshold: float = 0.5
        self.is_using_trained_model: bool = False
        self.analysis_mode: str = "RULE_BASED_FALLBACK"
        self.model_load_status: str = "Rule-based mode active"
        if use_trained_model and model_path is not None:
            self._load_trained_model(model_path)

        self._cycle_frames: List[np.ndarray] = []
        self._cycle_timestamps_ms: List[int] = []
        self._last_top_sample: Optional[Tuple[np.ndarray, int]] = None
        self._ml_feedback_remaining_frames: int = 0
        self._last_ml_confidence: Optional[float] = None

    def _load_trained_model(self, model_path: Union[str, Path]) -> None:
        """Load trained Push-Up GRU (.pth) or Random Forest (.joblib) with safe fallback."""
        candidate = Path(model_path)
        if not candidate.is_absolute() and not candidate.exists():
            candidate = Path(__file__).resolve().parent / candidate

        if not candidate.is_file():
            self.model_load_status = (
                f"Trained Push-Up model not found at '{model_path}'; using rule-based fallback."
            )
            return

        try:
            if candidate.suffix.lower() == ".pth":
                import torch
                from training.train_push_up_models import PushUpGRUClassifier

                ckpt = torch.load(candidate, map_location="cpu", weights_only=False)
                cfg = ckpt["model_config"]
                saved_feats = ckpt.get("feature_names")
                if saved_feats is not None and list(saved_feats) != list(PUSHUP_SEQ_FEATURE_NAMES):
                    raise ValueError("Saved GRU feature ordering mismatch.")
                model = PushUpGRUClassifier(
                    input_size=int(cfg["input_size"]),
                    hidden_size=int(cfg["hidden_size"]),
                    num_layers=int(cfg["num_layers"]),
                    dropout=float(cfg["dropout"]),
                    num_classes=int(cfg["num_classes"]),
                )
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                self._gru_model = model
                self._gru_mean = np.asarray(ckpt["seq_mean"], dtype=np.float32)
                self._gru_std = np.asarray(ckpt["seq_std"], dtype=np.float32)
                self.is_using_trained_model = True
                self.analysis_mode = "TRAINED_MODEL"
                self.model_load_status = f"Loaded trained GRU model from '{candidate.name}'."
                return

            artifact = joblib.load(candidate)
            pipeline = artifact.get("pipeline") if isinstance(artifact, dict) else artifact
            saved_feats = artifact.get("feature_names") if isinstance(artifact, dict) else None
            if pipeline is None or not hasattr(pipeline, "predict"):
                raise ValueError("Invalid classifier pipeline.")
            if saved_feats is not None and list(saved_feats) != list(PUSHUP_TABULAR_FEATURE_NAMES):
                raise ValueError("Saved RF feature ordering mismatch.")
            self._rf_pipeline = pipeline
            self._rf_threshold = (
                float(artifact.get("decision_threshold", 0.5)) if isinstance(artifact, dict) else 0.5
            )
            self.is_using_trained_model = True
            self.analysis_mode = "TRAINED_MODEL"
            self.model_load_status = f"Loaded trained RF model from '{candidate.name}'."
        except Exception as exc:
            self._gru_model = None
            self._rf_pipeline = None
            self.is_using_trained_model = False
            self.analysis_mode = "RULE_BASED_FALLBACK"
            self.model_load_status = (
                f"Failed to load Push-Up model ({exc}); using rule-based fallback."
            )

    def classify_sequence(
        self,
        sequence_frames: Sequence[np.ndarray] | np.ndarray,
        duration_sec: float = 2.0,
    ) -> Tuple[PostureStatus, Optional[float]]:
        """Classify a (N, 14) side-view push-up sequence using the loaded GRU or RF model."""
        if not self.is_using_trained_model:
            return PostureStatus.UNCERTAIN, None

        try:
            arr = np.asarray(sequence_frames, dtype=np.float32)
        except (TypeError, ValueError):
            return PostureStatus.UNCERTAIN, None

        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != len(PUSHUP_SEQ_FEATURE_NAMES):
            return PostureStatus.UNCERTAIN, None
        if not np.all(np.isfinite(arr)):
            return PostureStatus.UNCERTAIN, None

        vis_col = arr[:, 13]
        if (
            float(np.mean(vis_col)) < self.thresholds.min_landmark_visibility
            or float(np.min(vis_col)) < (self.thresholds.min_landmark_visibility * 0.5)
        ):
            return PostureStatus.UNCERTAIN, None

        resampled = resample_pushup_sequence(arr, target_length=PUSHUP_SEQUENCE_LENGTH)

        if self._gru_model is not None and self._gru_mean is not None and self._gru_std is not None:
            import torch

            x_norm = (resampled[None, :, :] - self._gru_mean) / self._gru_std
            with torch.no_grad():
                logits = self._gru_model(torch.tensor(x_norm, dtype=torch.float32))
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            prob_correct = float(probs[1])
            status = PostureStatus.CORRECT if prob_correct >= 0.5 else PostureStatus.INCORRECT
            return status, prob_correct

        if self._rf_pipeline is not None:
            tab = extract_pushup_tabular_features(arr, duration_sec=max(float(duration_sec), 0.1))
            if not np.all(np.isfinite(tab)):
                return PostureStatus.UNCERTAIN, None
            x_in = tab.reshape(1, -1).astype(np.float64)
            if hasattr(self._rf_pipeline, "predict_proba"):
                probs = self._rf_pipeline.predict_proba(x_in)[0]
                prob_correct = float(probs[1]) if len(probs) >= 2 else float(probs[0])
                status = (
                    PostureStatus.CORRECT
                    if prob_correct >= self._rf_threshold
                    else PostureStatus.INCORRECT
                )
                return status, prob_correct
            pred = int(self._rf_pipeline.predict(x_in)[0])
            return (PostureStatus.CORRECT if pred == 1 else PostureStatus.INCORRECT), None

        return PostureStatus.UNCERTAIN, None

    def reset(self) -> None:
        """Clear smoothing buffers, error persistence counters, and push-up cycle state."""
        self._clear_smoothing_buffers()
        self._active_side = None
        self._uncertain_streak = 0
        self._reset_error_state()
        self._reset_attempt_state()
        self._last_top_sample = None
        self._ml_feedback_remaining_frames = 0
        self._last_ml_confidence = None

    def analyze(self, pose_result: PoseDetectionResult) -> PostureAssessment:
        """Assess side-view push-up posture from extracted MediaPipe landmarks."""
        if not pose_result.detected:
            return self._handle_uncertain_frame()

        selection = self._select_side_landmarks(pose_result, self._SIDE_LANDMARK_SUFFIXES)
        if selection is None:
            return self._handle_uncertain_frame()

        side_name, points, visibility_score = selection
        self._uncertain_streak = 0

        if self._active_side is not None and self._active_side != side_name:
            self._clear_smoothing_buffers()
        self._active_side = side_name

        width = pose_result.frame_width
        height = pose_result.frame_height
        min_vis = self.thresholds.min_landmark_visibility

        shoulder = points["SHOULDER"]
        elbow = points["ELBOW"]
        wrist = points["WRIST"]
        hip = points["HIP"]
        ankle = points["ANKLE"]

        raw_elbow = calculate_angle(shoulder, elbow, wrist, width, height, min_vis)
        raw_alignment = calculate_angle(shoulder, hip, ankle, width, height, min_vis)
        raw_inclination = calculate_vertical_inclination(ankle, shoulder, width, height, min_vis)

        if raw_elbow is None or raw_alignment is None or raw_inclination is None:
            return self._handle_uncertain_frame()

        self._elbow_history.append(raw_elbow)
        self._alignment_history.append(raw_alignment)
        self._inclination_history.append(raw_inclination)

        smoothed_elbow = sum(self._elbow_history) / len(self._elbow_history)
        smoothed_alignment = sum(self._alignment_history) / len(self._alignment_history)
        smoothed_inclination = sum(self._inclination_history) / len(self._inclination_history)

        angle_labels = (
            ("Elbow", smoothed_elbow),
            ("Align", smoothed_alignment),
            ("Body", smoothed_inclination),
        )

        # Require horizontal/plank body orientation before evaluating push-up reps.
        if smoothed_inclination < self.thresholds.min_body_horizontal_inclination_deg:
            self._reset_error_state()
            self._reset_attempt_state()
            self._last_top_sample = None
            return PostureAssessment(
                posture_correct=False,
                posture_status=PostureStatus.UNCERTAIN,
                detected_form_issue="Assume horizontal push-up position",
                active_side=side_name,
                depth_reached=False,
                landmarks_reliable=True,
                side_visibility_score=visibility_score,
                elbow_angle=smoothed_elbow,
                body_alignment_angle=smoothed_alignment,
                primary_angle=smoothed_elbow,
                secondary_angle=smoothed_alignment,
                angle_labels=angle_labels,
                analysis_mode=self.analysis_mode,
            )

        extracted_ml = (
            extract_frame_pushup_features(
                pose_result,
                min_visibility=self.thresholds.min_landmark_visibility,
                preferred_side=side_name,
            )
            if self.is_using_trained_model
            else None
        )

        cycle_form_status: Optional[PostureStatus] = None
        cycle_conf: Optional[float] = self._last_ml_confidence
        was_in_attempt = self._in_pushup_attempt
        was_depth_reached = self._attempt_depth_reached

        if smoothed_elbow >= self.thresholds.top_elbow_angle_min:
            if (
                self.is_using_trained_model
                and was_in_attempt
                and was_depth_reached
                and len(self._cycle_frames) >= 4
            ):
                if extracted_ml is not None:
                    self._cycle_frames.append(extracted_ml.features)
                    self._cycle_timestamps_ms.append(extracted_ml.timestamp_ms)
                duration_sec = (
                    max(
                        float(self._cycle_timestamps_ms[-1] - self._cycle_timestamps_ms[0]) / 1000.0,
                        len(self._cycle_frames) / 15.0,
                    )
                    if len(self._cycle_timestamps_ms) >= 2
                    else 1.0
                )
                raw_ml_status, cycle_conf = self.classify_sequence(
                    self._cycle_frames, duration_sec=duration_sec
                )
                self._last_ml_confidence = cycle_conf
                if raw_ml_status == PostureStatus.INCORRECT and (
                    cycle_conf is None or cycle_conf < 0.30
                ):
                    cycle_form_status = PostureStatus.INCORRECT
                    self._ml_feedback_remaining_frames = 20
                elif raw_ml_status == PostureStatus.UNCERTAIN:
                    cycle_form_status = PostureStatus.UNCERTAIN
                    self._ml_feedback_remaining_frames = 0
                else:
                    cycle_form_status = PostureStatus.CORRECT
                    self._ml_feedback_remaining_frames = 0

            if extracted_ml is not None:
                self._last_top_sample = (extracted_ml.features, extracted_ml.timestamp_ms)
            self._reset_attempt_state()
            shallow_reversal = False
        else:
            shallow_reversal = self._update_depth_tracking(smoothed_elbow)
            if extracted_ml is not None and (
                self._in_pushup_attempt or smoothed_elbow < self.thresholds.top_elbow_angle_min
            ):
                if not self._cycle_frames and self._last_top_sample is not None:
                    self._cycle_frames.append(self._last_top_sample[0])
                    self._cycle_timestamps_ms.append(self._last_top_sample[1])
                self._cycle_frames.append(extracted_ml.features)
                self._cycle_timestamps_ms.append(extracted_ml.timestamp_ms)
                if len(self._cycle_frames) > 240:
                    self._cycle_frames = self._cycle_frames[-240:]
                    self._cycle_timestamps_ms = self._cycle_timestamps_ms[-240:]
                self._ml_feedback_remaining_frames = 0

        raw_issue = self._evaluate_form_rules(
            body_alignment=smoothed_alignment,
            shoulder=shoulder,
            hip=hip,
            ankle=ankle,
            shallow_reversal=shallow_reversal,
        )
        confirmed_issue = self._update_error_persistence(raw_issue)

        if confirmed_issue is not None:
            status = PostureStatus.INCORRECT
        elif self.is_using_trained_model and self._ml_feedback_remaining_frames > 0:
            self._ml_feedback_remaining_frames -= 1
            status = PostureStatus.INCORRECT
            confirmed_issue = "Trained model detected incorrect push-up form"
        else:
            status = PostureStatus.CORRECT

        return PostureAssessment(
            posture_correct=(status == PostureStatus.CORRECT),
            posture_status=status,
            detected_form_issue=confirmed_issue,
            active_side=side_name,
            depth_reached=(
                was_depth_reached if cycle_form_status is not None else self._attempt_depth_reached
            ),
            landmarks_reliable=True,
            side_visibility_score=visibility_score,
            elbow_angle=smoothed_elbow,
            body_alignment_angle=smoothed_alignment,
            primary_angle=smoothed_elbow,
            secondary_angle=smoothed_alignment,
            angle_labels=angle_labels,
            analysis_mode=self.analysis_mode,
            cycle_form_status=cycle_form_status,
            model_confidence=cycle_conf,
        )

    def _update_depth_tracking(self, elbow_angle: float) -> bool:
        """Track push-up descent/ascent depth and detect shallow ascent reversals."""
        if elbow_angle >= self.thresholds.top_elbow_angle_min:
            self._reset_attempt_state()
            return False

        if elbow_angle <= self.thresholds.descent_elbow_angle_max:
            self._in_pushup_attempt = True

        if not self._in_pushup_attempt:
            return False

        if self._min_elbow_in_attempt is None or elbow_angle < self._min_elbow_in_attempt:
            self._min_elbow_in_attempt = elbow_angle

        if elbow_angle <= self.thresholds.target_bottom_elbow_angle_max:
            self._attempt_depth_reached = True

        if self._attempt_depth_reached or self._min_elbow_in_attempt is None:
            return False

        return (
            elbow_angle - self._min_elbow_in_attempt
            >= self.thresholds.ascent_reversal_hysteresis_deg
        )

    def _evaluate_form_rules(
        self,
        body_alignment: float,
        shoulder: PoseLandmarkPoint,
        hip: PoseLandmarkPoint,
        ankle: PoseLandmarkPoint,
        shallow_reversal: bool,
    ) -> Optional[str]:
        """Check plank alignment (sag vs pike) and push-up depth."""
        if body_alignment < self.thresholds.min_body_alignment_angle_deg:
            dx = ankle.x - shoulder.x
            if abs(dx) > 1e-6:
                t = (hip.x - shoulder.x) / dx
                line_y_at_hip = shoulder.y + t * (ankle.y - shoulder.y)
                if hip.y > line_y_at_hip:
                    return "Hip sagging - keep body straight"
                return "Hips too high - flatten plank"
            return "Body alignment broken"

        if shallow_reversal:
            return "Insufficient push-up depth"

        return None

    def _handle_uncertain_frame(self) -> PostureAssessment:
        """Handle missing person or low-visibility frames without marking INCORRECT."""
        self._uncertain_streak += 1
        if self._uncertain_streak >= self.thresholds.reset_after_uncertain_frames:
            self._clear_smoothing_buffers()
            self._reset_error_state()
            self._reset_attempt_state()
            self._last_top_sample = None
            self._ml_feedback_remaining_frames = 0
            self._active_side = None

        return PostureAssessment(
            posture_correct=False,
            posture_status=PostureStatus.UNCERTAIN,
            landmarks_reliable=False,
            angle_labels=(("Elbow", None), ("Align", None), ("Body", None)),
            analysis_mode=self.analysis_mode,
        )

    def _clear_smoothing_buffers(self) -> None:
        self._elbow_history.clear()
        self._alignment_history.clear()
        self._inclination_history.clear()

    def _reset_attempt_state(self) -> None:
        self._in_pushup_attempt = False
        self._min_elbow_in_attempt = None
        self._attempt_depth_reached = False
        self._cycle_frames.clear()
        self._cycle_timestamps_ms.clear()


@dataclass(frozen=True)
class ShoulderThresholds:
    """Configurable heuristic thresholds for front-view overhead shoulder press assessment."""

    min_landmark_visibility: float = 0.4
    smoothing_window: int = 3
    rack_abduction_angle_max: float = 112.0
    press_start_abduction_min: float = 118.0
    target_overhead_abduction_min: float = 135.0
    target_overhead_elbow_min: float = 132.0
    lowering_reversal_hysteresis_deg: float = 10.0
    max_asymmetry_deg: float = 28.0
    max_shoulder_tilt_deg: float = 14.0
    max_torso_inclination_deg: float = 20.0
    min_error_persistence_frames: int = 3
    reset_after_uncertain_frames: int = 10


@dataclass(frozen=True)
class AbsThresholds:
    """Configurable heuristic thresholds for front-view standing side-bend abs assessment."""

    min_landmark_visibility: float = 0.4
    smoothing_window: int = 3
    neutral_inclination_max_deg: float = 9.0
    bend_start_inclination_min_deg: float = 10.5
    target_bend_inclination_min_deg: float = 14.0
    return_reversal_hysteresis_deg: float = 3.5
    max_hip_tilt_deg: float = 14.0
    min_error_persistence_frames: int = 3
    reset_after_uncertain_frames: int = 10


class _TrainedSequenceClassifierMixin:
    """Shared GRU (.pth) and Random Forest (.joblib) loader and sequence scorer."""

    def _init_model_state(
        self,
        exercise_label: str,
        seq_feature_names: Tuple[str, ...],
        tab_feature_names: Tuple[str, ...],
        sequence_length: int,
        vis_col_idx: int,
        resampler: Any,
        tab_extractor: Any,
        min_visibility: float,
        model_path: Optional[Union[str, Path]],
        use_trained_model: bool,
    ) -> None:
        self._ml_exercise_label = exercise_label
        self._ml_seq_feature_names = seq_feature_names
        self._ml_tab_feature_names = tab_feature_names
        self._ml_seq_len = sequence_length
        self._ml_vis_col_idx = vis_col_idx
        self._ml_resampler = resampler
        self._ml_tab_extractor = tab_extractor
        self._ml_min_vis = min_visibility

        self._gru_model: Any = None
        self._gru_mean: Optional[np.ndarray] = None
        self._gru_std: Optional[np.ndarray] = None
        self._rf_pipeline: Any = None
        self._rf_threshold: float = 0.5
        self.is_using_trained_model: bool = False
        self.analysis_mode: str = "RULE_BASED_FALLBACK"
        self.model_load_status: str = "Rule-based mode active"
        if use_trained_model and model_path is not None:
            self._load_trained_model(model_path)

    def _load_trained_model(self, model_path: Union[str, Path]) -> None:
        candidate = Path(model_path)
        if not candidate.is_absolute() and not candidate.exists():
            candidate = Path(__file__).resolve().parent / candidate
        if not candidate.is_file():
            self.model_load_status = (
                f"Trained {self._ml_exercise_label} model not found at '{model_path}'; using rule-based fallback."
            )
            return

        try:
            if candidate.suffix.lower() == ".pth":
                import torch
                from training.train_shoulder_abs import ExerciseGRUClassifier

                ckpt = torch.load(candidate, map_location="cpu", weights_only=False)
                cfg = ckpt["model_config"]
                saved_feats = ckpt.get("feature_names")
                if saved_feats is not None and list(saved_feats) != list(self._ml_seq_feature_names):
                    raise ValueError("Saved GRU feature ordering mismatch.")
                model = ExerciseGRUClassifier(
                    input_size=int(cfg["input_size"]),
                    hidden_size=int(cfg["hidden_size"]),
                    num_layers=int(cfg["num_layers"]),
                    dropout=float(cfg["dropout"]),
                    num_classes=int(cfg["num_classes"]),
                )
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                self._gru_model = model
                self._gru_mean = np.asarray(ckpt["seq_mean"], dtype=np.float32)
                self._gru_std = np.asarray(ckpt["seq_std"], dtype=np.float32)
                self.is_using_trained_model = True
                self.analysis_mode = "TRAINED_MODEL"
                self.model_load_status = f"Loaded trained GRU model from '{candidate.name}'."
                return

            artifact = joblib.load(candidate)
            pipeline = artifact.get("pipeline") if isinstance(artifact, dict) else artifact
            saved_feats = artifact.get("feature_names") if isinstance(artifact, dict) else None
            if pipeline is None or not hasattr(pipeline, "predict"):
                raise ValueError("Invalid classifier pipeline.")
            if saved_feats is not None and list(saved_feats) != list(self._ml_tab_feature_names):
                raise ValueError("Saved RF feature ordering mismatch.")
            self._rf_pipeline = pipeline
            self._rf_threshold = (
                float(artifact.get("decision_threshold", 0.5)) if isinstance(artifact, dict) else 0.5
            )
            self.is_using_trained_model = True
            self.analysis_mode = "TRAINED_MODEL"
            self.model_load_status = f"Loaded trained RF model from '{candidate.name}'."
        except Exception as exc:
            self._gru_model = None
            self._rf_pipeline = None
            self.is_using_trained_model = False
            self.analysis_mode = "RULE_BASED_FALLBACK"
            self.model_load_status = (
                f"Failed to load {self._ml_exercise_label} model ({exc}); using rule-based fallback."
            )

    def classify_sequence(
        self,
        sequence_frames: Sequence[np.ndarray] | np.ndarray,
        duration_sec: float = 2.0,
    ) -> Tuple[PostureStatus, Optional[float]]:
        """Classify a movement sequence using the trained RF or GRU model."""
        if not self.is_using_trained_model:
            return PostureStatus.UNCERTAIN, None
        try:
            arr = np.asarray(sequence_frames, dtype=np.float32)
        except (TypeError, ValueError):
            return PostureStatus.UNCERTAIN, None

        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != len(self._ml_seq_feature_names):
            return PostureStatus.UNCERTAIN, None
        if not np.all(np.isfinite(arr)):
            return PostureStatus.UNCERTAIN, None

        vis_col = arr[:, self._ml_vis_col_idx]
        if float(np.mean(vis_col)) < self._ml_min_vis or float(np.min(vis_col)) < (self._ml_min_vis * 0.5):
            return PostureStatus.UNCERTAIN, None

        resampled = self._ml_resampler(arr, target_length=self._ml_seq_len)

        if self._gru_model is not None and self._gru_mean is not None and self._gru_std is not None:
            import torch

            x_norm = (resampled[None, :, :] - self._gru_mean) / self._gru_std
            with torch.no_grad():
                logits = self._gru_model(torch.tensor(x_norm, dtype=torch.float32))
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            prob_correct = float(probs[1])
            return (PostureStatus.CORRECT if prob_correct >= 0.5 else PostureStatus.INCORRECT), prob_correct

        if self._rf_pipeline is not None:
            tab = self._ml_tab_extractor(resampled, duration_sec=max(float(duration_sec), 0.1))
            if not np.all(np.isfinite(tab)):
                return PostureStatus.UNCERTAIN, None
            x_in = tab.reshape(1, -1).astype(np.float64)
            if hasattr(self._rf_pipeline, "predict_proba"):
                probs = self._rf_pipeline.predict_proba(x_in)[0]
                prob_correct = float(probs[1]) if len(probs) >= 2 else float(probs[0])
                status = PostureStatus.CORRECT if prob_correct >= self._rf_threshold else PostureStatus.INCORRECT
                return status, prob_correct
            pred = int(self._rf_pipeline.predict(x_in)[0])
            return (PostureStatus.CORRECT if pred == 1 else PostureStatus.INCORRECT), None

        return PostureStatus.UNCERTAIN, None


class ShoulderPostureAnalyzer(_TrainedSequenceClassifierMixin, _BaseSideAnalyzer):
    """Front-view dumbbell overhead shoulder press analyzer with ML classification and rule fallback."""

    def __init__(
        self,
        thresholds: Optional[ShoulderThresholds] = None,
        model_path: Optional[Union[str, Path]] = DEFAULT_SHOULDER_MODEL_PATH,
        use_trained_model: bool = True,
    ) -> None:
        self.thresholds = thresholds or ShoulderThresholds()
        _BaseSideAnalyzer.__init__(
            self,
            min_landmark_visibility=self.thresholds.min_landmark_visibility,
            min_error_persistence_frames=self.thresholds.min_error_persistence_frames,
            reset_after_uncertain_frames=self.thresholds.reset_after_uncertain_frames,
        )
        self._init_model_state(
            exercise_label="Shoulders",
            seq_feature_names=SHOULDER_SEQ_FEATURE_NAMES,
            tab_feature_names=SHOULDER_TABULAR_FEATURE_NAMES,
            sequence_length=SHOULDER_SEQUENCE_LENGTH,
            vis_col_idx=17,
            resampler=resample_shoulder_sequence,
            tab_extractor=extract_shoulder_tabular_features,
            min_visibility=self.thresholds.min_landmark_visibility,
            model_path=model_path,
            use_trained_model=use_trained_model,
        )
        w = self.thresholds.smoothing_window
        self._l_elb_hist: Deque[float] = deque(maxlen=w)
        self._r_elb_hist: Deque[float] = deque(maxlen=w)
        self._l_abd_hist: Deque[float] = deque(maxlen=w)
        self._r_abd_hist: Deque[float] = deque(maxlen=w)
        self._torso_hist: Deque[float] = deque(maxlen=w)
        self._tilt_hist: Deque[float] = deque(maxlen=w)

        self._in_attempt: bool = False
        self._max_abd_in_attempt: Optional[float] = None
        self._overhead_reached: bool = False
        self._cycle_frames: List[np.ndarray] = []
        self._cycle_timestamps_ms: List[int] = []
        self._last_rack_sample: Optional[Tuple[np.ndarray, int]] = None
        self._ml_feedback_remaining_frames: int = 0
        self._last_ml_confidence: Optional[float] = None

    def reset(self) -> None:
        self._clear_buffers()
        self._uncertain_streak = 0
        self._reset_error_state()
        self._reset_attempt_state()
        self._last_rack_sample = None
        self._ml_feedback_remaining_frames = 0
        self._last_ml_confidence = None

    def analyze(self, pose_result: PoseDetectionResult) -> PostureAssessment:
        extracted = extract_frame_shoulder_features(pose_result, self.thresholds.min_landmark_visibility)
        if extracted is None:
            return self._handle_uncertain_frame()

        self._uncertain_streak = 0
        self._l_elb_hist.append(extracted.left_elbow_angle)
        self._r_elb_hist.append(extracted.right_elbow_angle)
        self._l_abd_hist.append(extracted.left_shoulder_abduction)
        self._r_abd_hist.append(extracted.right_shoulder_abduction)
        self._torso_hist.append(extracted.torso_inclination)
        self._tilt_hist.append(extracted.shoulder_tilt_deg)

        l_elb = sum(self._l_elb_hist) / len(self._l_elb_hist)
        r_elb = sum(self._r_elb_hist) / len(self._r_elb_hist)
        l_abd = sum(self._l_abd_hist) / len(self._l_abd_hist)
        r_abd = sum(self._r_abd_hist) / len(self._r_abd_hist)
        mean_elb = 0.5 * (l_elb + r_elb)
        mean_abd = 0.5 * (l_abd + r_abd)
        torso_inc = sum(self._torso_hist) / len(self._torso_hist)
        sh_tilt = sum(self._tilt_hist) / len(self._tilt_hist)

        cycle_form_status: Optional[PostureStatus] = None
        cycle_conf: Optional[float] = self._last_ml_confidence
        was_in_attempt = self._in_attempt
        was_overhead = self._overhead_reached

        if mean_abd <= self.thresholds.rack_abduction_angle_max:
            if (
                self.is_using_trained_model
                and was_in_attempt
                and was_overhead
                and len(self._cycle_frames) >= 4
            ):
                self._cycle_frames.append(extracted.features)
                self._cycle_timestamps_ms.append(extracted.timestamp_ms)
                dur = (
                    max(float(self._cycle_timestamps_ms[-1] - self._cycle_timestamps_ms[0]) / 1000.0, len(self._cycle_frames) / 15.0)
                    if len(self._cycle_timestamps_ms) >= 2
                    else 1.0
                )
                raw_ml, cycle_conf = self.classify_sequence(self._cycle_frames, duration_sec=dur)
                self._last_ml_confidence = cycle_conf
                if raw_ml == PostureStatus.INCORRECT and (cycle_conf is None or cycle_conf < 0.30):
                    cycle_form_status = PostureStatus.INCORRECT
                    self._ml_feedback_remaining_frames = 20
                elif raw_ml == PostureStatus.UNCERTAIN:
                    cycle_form_status = PostureStatus.UNCERTAIN
                    self._ml_feedback_remaining_frames = 0
                else:
                    cycle_form_status = PostureStatus.CORRECT
                    self._ml_feedback_remaining_frames = 0
            self._last_rack_sample = (extracted.features, extracted.timestamp_ms)
            self._reset_attempt_state()
            shallow_reversal = False
        else:
            shallow_reversal = self._update_rom_tracking(mean_abd, mean_elb)
            if not self._cycle_frames and self._last_rack_sample is not None:
                self._cycle_frames.append(self._last_rack_sample[0])
                self._cycle_timestamps_ms.append(self._last_rack_sample[1])
            self._cycle_frames.append(extracted.features)
            self._cycle_timestamps_ms.append(extracted.timestamp_ms)
            if len(self._cycle_frames) > 240:
                self._cycle_frames = self._cycle_frames[-240:]
                self._cycle_timestamps_ms = self._cycle_timestamps_ms[-240:]
            self._ml_feedback_remaining_frames = 0

        raw_issue = self._evaluate_rules(l_abd, r_abd, l_elb, r_elb, torso_inc, sh_tilt, shallow_reversal)
        confirmed_issue = self._update_error_persistence(raw_issue)
        if confirmed_issue is not None:
            status = PostureStatus.INCORRECT
        elif self.is_using_trained_model and self._ml_feedback_remaining_frames > 0:
            self._ml_feedback_remaining_frames -= 1
            status = PostureStatus.INCORRECT
            confirmed_issue = "Trained model detected incorrect shoulder press form"
        else:
            status = PostureStatus.CORRECT

        return PostureAssessment(
            posture_correct=(status == PostureStatus.CORRECT),
            posture_status=status,
            torso_angle=torso_inc,
            detected_form_issue=confirmed_issue,
            active_side="LEFT" if l_abd >= r_abd else "RIGHT",
            depth_reached=(was_overhead if cycle_form_status is not None else self._overhead_reached),
            landmarks_reliable=True,
            side_visibility_score=extracted.mean_visibility,
            primary_angle=mean_abd,
            secondary_angle=mean_elb,
            angle_labels=(("L-Sh", l_abd), ("R-Sh", r_abd), ("Elb", mean_elb)),
            analysis_mode=self.analysis_mode,
            cycle_form_status=cycle_form_status,
            model_confidence=cycle_conf,
            left_elbow_angle=l_elb,
            right_elbow_angle=r_elb,
            left_upper_arm_angle=l_abd,
            right_upper_arm_angle=r_abd,
            left_arm_valid=True,
            right_arm_valid=True,
        )

    def _update_rom_tracking(self, mean_abd: float, mean_elb: float) -> bool:
        if mean_abd >= self.thresholds.press_start_abduction_min:
            self._in_attempt = True
        if not self._in_attempt:
            return False
        if self._max_abd_in_attempt is None or mean_abd > self._max_abd_in_attempt:
            self._max_abd_in_attempt = mean_abd
        if (
            mean_abd >= self.thresholds.target_overhead_abduction_min
            and mean_elb >= self.thresholds.target_overhead_elbow_min
        ):
            self._overhead_reached = True
        if self._overhead_reached or self._max_abd_in_attempt is None:
            return False
        return (self._max_abd_in_attempt - mean_abd) >= self.thresholds.lowering_reversal_hysteresis_deg

    def _evaluate_rules(
        self,
        l_abd: float,
        r_abd: float,
        l_elb: float,
        r_elb: float,
        torso_inc: float,
        sh_tilt: float,
        shallow_reversal: bool,
    ) -> Optional[str]:
        if torso_inc > self.thresholds.max_torso_inclination_deg:
            return "Excessive torso lean - keep core tight"
        if (
            abs(l_abd - r_abd) > self.thresholds.max_asymmetry_deg
            or abs(l_elb - r_elb) > self.thresholds.max_asymmetry_deg
            or sh_tilt > self.thresholds.max_shoulder_tilt_deg
        ):
            return "Uneven press - keep both arms balanced"
        if shallow_reversal:
            return "Press higher for full shoulder lockout"
        return None

    def _handle_uncertain_frame(self) -> PostureAssessment:
        self._uncertain_streak += 1
        if self._uncertain_streak >= self.thresholds.reset_after_uncertain_frames:
            self.reset()
        return PostureAssessment(
            posture_correct=False,
            posture_status=PostureStatus.UNCERTAIN,
            landmarks_reliable=False,
            angle_labels=(("L-Sh", None), ("R-Sh", None), ("Elb", None)),
            analysis_mode=self.analysis_mode,
        )

    def _clear_buffers(self) -> None:
        self._l_elb_hist.clear()
        self._r_elb_hist.clear()
        self._l_abd_hist.clear()
        self._r_abd_hist.clear()
        self._torso_hist.clear()
        self._tilt_hist.clear()

    def _reset_attempt_state(self) -> None:
        self._in_attempt = False
        self._max_abd_in_attempt = None
        self._overhead_reached = False
        self._cycle_frames.clear()
        self._cycle_timestamps_ms.clear()


class AbsPostureAnalyzer(_TrainedSequenceClassifierMixin, _BaseSideAnalyzer):
    """Front-view standing oblique side-bend abs analyzer with ML support and rule fallback."""

    def __init__(
        self,
        thresholds: Optional[AbsThresholds] = None,
        model_path: Optional[Union[str, Path]] = DEFAULT_ABS_MODEL_PATH,
        use_trained_model: bool = True,
    ) -> None:
        self.thresholds = thresholds or AbsThresholds()
        _BaseSideAnalyzer.__init__(
            self,
            min_landmark_visibility=self.thresholds.min_landmark_visibility,
            min_error_persistence_frames=self.thresholds.min_error_persistence_frames,
            reset_after_uncertain_frames=self.thresholds.reset_after_uncertain_frames,
        )
        self._init_model_state(
            exercise_label="Abs",
            seq_feature_names=ABS_SEQ_FEATURE_NAMES,
            tab_feature_names=ABS_TABULAR_FEATURE_NAMES,
            sequence_length=ABS_SEQUENCE_LENGTH,
            vis_col_idx=13,
            resampler=resample_abs_sequence,
            tab_extractor=extract_abs_tabular_features,
            min_visibility=self.thresholds.min_landmark_visibility,
            model_path=model_path,
            use_trained_model=use_trained_model,
        )
        w = self.thresholds.smoothing_window
        self._abs_inc_hist: Deque[float] = deque(maxlen=w)
        self._sh_tilt_hist: Deque[float] = deque(maxlen=w)
        self._hip_tilt_hist: Deque[float] = deque(maxlen=w)

        self._in_attempt: bool = False
        self._max_inc_in_attempt: Optional[float] = None
        self._bend_reached: bool = False
        self._cycle_frames: List[np.ndarray] = []
        self._cycle_timestamps_ms: List[int] = []
        self._last_neutral_sample: Optional[Tuple[np.ndarray, int]] = None
        self._ml_feedback_remaining_frames: int = 0
        self._last_ml_confidence: Optional[float] = None

    def reset(self) -> None:
        self._abs_inc_hist.clear()
        self._sh_tilt_hist.clear()
        self._hip_tilt_hist.clear()
        self._uncertain_streak = 0
        self._reset_error_state()
        self._reset_attempt_state()
        self._last_neutral_sample = None
        self._ml_feedback_remaining_frames = 0
        self._last_ml_confidence = None

    def analyze(self, pose_result: PoseDetectionResult) -> PostureAssessment:
        extracted = extract_frame_abs_features(pose_result, self.thresholds.min_landmark_visibility)
        if extracted is None:
            return self._handle_uncertain_frame()

        self._uncertain_streak = 0
        self._abs_inc_hist.append(extracted.abs_torso_inclination)
        self._sh_tilt_hist.append(abs(extracted.shoulder_tilt_deg))
        self._hip_tilt_hist.append(abs(extracted.hip_tilt_deg))

        abs_inc = sum(self._abs_inc_hist) / len(self._abs_inc_hist)
        sh_tilt = sum(self._sh_tilt_hist) / len(self._sh_tilt_hist)
        hip_tilt = sum(self._hip_tilt_hist) / len(self._hip_tilt_hist)

        cycle_form_status: Optional[PostureStatus] = None
        cycle_conf: Optional[float] = self._last_ml_confidence
        was_in_attempt = self._in_attempt
        was_bend = self._bend_reached

        if abs_inc <= self.thresholds.neutral_inclination_max_deg:
            if (
                self.is_using_trained_model
                and was_in_attempt
                and was_bend
                and len(self._cycle_frames) >= 4
            ):
                self._cycle_frames.append(extracted.features)
                self._cycle_timestamps_ms.append(extracted.timestamp_ms)
                dur = (
                    max(float(self._cycle_timestamps_ms[-1] - self._cycle_timestamps_ms[0]) / 1000.0, len(self._cycle_frames) / 15.0)
                    if len(self._cycle_timestamps_ms) >= 2
                    else 1.0
                )
                raw_ml, cycle_conf = self.classify_sequence(self._cycle_frames, duration_sec=dur)
                self._last_ml_confidence = cycle_conf
                if raw_ml == PostureStatus.INCORRECT and (cycle_conf is None or cycle_conf < 0.30):
                    cycle_form_status = PostureStatus.INCORRECT
                    self._ml_feedback_remaining_frames = 20
                elif raw_ml == PostureStatus.UNCERTAIN:
                    cycle_form_status = PostureStatus.UNCERTAIN
                    self._ml_feedback_remaining_frames = 0
                else:
                    cycle_form_status = PostureStatus.CORRECT
                    self._ml_feedback_remaining_frames = 0
            self._last_neutral_sample = (extracted.features, extracted.timestamp_ms)
            self._reset_attempt_state()
            shallow_reversal = False
        else:
            shallow_reversal = self._update_bend_tracking(abs_inc)
            if not self._cycle_frames and self._last_neutral_sample is not None:
                self._cycle_frames.append(self._last_neutral_sample[0])
                self._cycle_timestamps_ms.append(self._last_neutral_sample[1])
            self._cycle_frames.append(extracted.features)
            self._cycle_timestamps_ms.append(extracted.timestamp_ms)
            if len(self._cycle_frames) > 240:
                self._cycle_frames = self._cycle_frames[-240:]
                self._cycle_timestamps_ms = self._cycle_timestamps_ms[-240:]
            self._ml_feedback_remaining_frames = 0

        raw_issue = None
        if hip_tilt > self.thresholds.max_hip_tilt_deg:
            raw_issue = "Keep hips level - isolate obliques"
        elif shallow_reversal:
            raw_issue = "Bend deeper to engage obliques"

        confirmed_issue = self._update_error_persistence(raw_issue)
        if confirmed_issue is not None:
            status = PostureStatus.INCORRECT
        elif self.is_using_trained_model and self._ml_feedback_remaining_frames > 0:
            self._ml_feedback_remaining_frames -= 1
            status = PostureStatus.INCORRECT
            confirmed_issue = "Trained model detected incorrect side-bend form"
        else:
            status = PostureStatus.CORRECT

        active_side = "LEFT" if extracted.signed_torso_inclination <= 0 else "RIGHT"
        return PostureAssessment(
            posture_correct=(status == PostureStatus.CORRECT),
            posture_status=status,
            torso_angle=abs_inc,
            detected_form_issue=confirmed_issue,
            active_side=active_side,
            depth_reached=(was_bend if cycle_form_status is not None else self._bend_reached),
            landmarks_reliable=True,
            side_visibility_score=extracted.mean_visibility,
            primary_angle=abs_inc,
            secondary_angle=sh_tilt,
            angle_labels=(("Bend", abs_inc), ("Tilt", sh_tilt), ("Hip", hip_tilt)),
            analysis_mode=self.analysis_mode,
            cycle_form_status=cycle_form_status,
            model_confidence=cycle_conf,
        )

    def _update_bend_tracking(self, abs_inc: float) -> bool:
        if abs_inc >= self.thresholds.bend_start_inclination_min_deg:
            self._in_attempt = True
        if not self._in_attempt:
            return False
        if self._max_inc_in_attempt is None or abs_inc > self._max_inc_in_attempt:
            self._max_inc_in_attempt = abs_inc
        if abs_inc >= self.thresholds.target_bend_inclination_min_deg:
            self._bend_reached = True
        if self._bend_reached or self._max_inc_in_attempt is None:
            return False
        return (self._max_inc_in_attempt - abs_inc) >= self.thresholds.return_reversal_hysteresis_deg

    def _handle_uncertain_frame(self) -> PostureAssessment:
        self._uncertain_streak += 1
        if self._uncertain_streak >= self.thresholds.reset_after_uncertain_frames:
            self.reset()
        return PostureAssessment(
            posture_correct=False,
            posture_status=PostureStatus.UNCERTAIN,
            landmarks_reliable=False,
            angle_labels=(("Bend", None), ("Tilt", None), ("Hip", None)),
            analysis_mode=self.analysis_mode,
        )

    def _reset_attempt_state(self) -> None:
        self._in_attempt = False
        self._max_inc_in_attempt = None
        self._bend_reached = False
        self._cycle_frames.clear()
        self._cycle_timestamps_ms.clear()
