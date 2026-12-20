"""Exercise repetition counting state machines for squats, bicep curls, and push-ups."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import math
import time
from typing import Dict, List, Optional, Union

from posture_analysis import PostureAssessment, PostureStatus


class SquatPhase(str, Enum):
    """Movement phases for a single squat repetition cycle."""

    STANDING = "STANDING"
    DESCENDING = "DESCENDING"
    BOTTOM = "BOTTOM"
    ASCENDING = "ASCENDING"
    COMPLETED = "COMPLETED"


class CurlPhase(str, Enum):
    """Movement phases for a single bicep curl repetition cycle."""

    EXTENDED = "EXTENDED"
    CURLING = "CURLING"
    PEAK = "PEAK"
    LOWERING = "LOWERING"
    COMPLETED = "COMPLETED"


class PushUpPhase(str, Enum):
    """Movement phases for a single push-up repetition cycle."""

    TOP_PLANK = "TOP_PLANK"
    DESCENDING = "DESCENDING"
    BOTTOM = "BOTTOM"
    ASCENDING = "ASCENDING"
    COMPLETED = "COMPLETED"


class ShoulderPhase(str, Enum):
    """Movement phases for a single overhead shoulder-press cycle."""

    RACKED = "RACKED"
    PRESSING = "PRESSING"
    OVERHEAD = "OVERHEAD"
    LOWERING = "LOWERING"
    COMPLETED = "COMPLETED"


class AbsPhase(str, Enum):
    """Movement phases for a single standing side-bend abs cycle."""

    NEUTRAL = "NEUTRAL"
    BENDING = "BENDING"
    PEAK_BEND = "PEAK_BEND"
    RETURNING = "RETURNING"
    COMPLETED = "COMPLETED"


ExercisePhase = Union[SquatPhase, CurlPhase, PushUpPhase, ShoulderPhase, AbsPhase]


@dataclass(frozen=True)
class SquatCounterThresholds:
    """Configurable hysteresis and debounce thresholds for squat repetition counting.

    Note:
        These defaults are adjustable prototype heuristic values designed to match
        SquatThresholds in posture_analysis.py, not universal biomechanical standards.
    """

    standing_enter_knee_angle: float = 152.0
    standing_enter_hip_angle: float = 120.0
    descent_enter_knee_angle: float = 142.0
    descent_enter_hip_angle: float = 155.0
    bottom_enter_knee_angle: float = 115.0
    bottom_enter_hip_angle: float = 135.0
    bottom_exit_knee_angle: float = 123.0
    ascent_reversal_hysteresis_deg: float = 8.0
    min_rep_duration_ms: float = 350.0
    min_rep_frames: int = 4
    max_lost_tracking_frames: int = 15

    def __post_init__(self) -> None:
        _validate_cycle_thresholds(
            start_min=self.standing_enter_knee_angle,
            flex_max=self.descent_enter_knee_angle,
            peak_max=self.bottom_enter_knee_angle,
            peak_exit_min=self.bottom_exit_knee_angle,
            min_rep_duration_ms=self.min_rep_duration_ms,
            min_rep_frames=self.min_rep_frames,
        )


@dataclass(frozen=True)
class BicepCurlCounterThresholds:
    """Configurable hysteresis and debounce thresholds calibrated on Fitness-7 curls.

    Note:
        These defaults are adjustable prototype heuristic values calibrated from
        Fitness-7 front-view training/validation distributions, not universal standards.
    """

    extended_enter_elbow_angle: float = 140.0
    curl_enter_elbow_angle: float = 130.0
    peak_enter_elbow_angle: float = 70.0
    peak_exit_elbow_angle: float = 80.0
    lowering_reversal_hysteresis_deg: float = 8.0
    min_rom_deg: float = 50.0
    min_rep_duration_ms: float = 350.0
    min_rep_frames: int = 3
    max_lost_tracking_frames: int = 15

    def __post_init__(self) -> None:
        _validate_cycle_thresholds(
            start_min=self.extended_enter_elbow_angle,
            flex_max=self.curl_enter_elbow_angle,
            peak_max=self.peak_enter_elbow_angle,
            peak_exit_min=self.peak_exit_elbow_angle,
            min_rep_duration_ms=self.min_rep_duration_ms,
            min_rep_frames=self.min_rep_frames,
        )


@dataclass(frozen=True)
class PushUpCounterThresholds:
    """Configurable hysteresis and debounce thresholds for push-up repetition counting.

    Note:
        These defaults are adjustable prototype heuristic values designed to match
        PushUpThresholds in posture_analysis.py, not universal standards.
    """

    top_enter_elbow_angle: float = 155.0
    top_enter_alignment_angle: float = 155.0
    descent_enter_elbow_angle: float = 145.0
    bottom_enter_elbow_angle: float = 95.0
    bottom_exit_elbow_angle: float = 105.0
    ascent_reversal_hysteresis_deg: float = 8.0
    min_rep_duration_ms: float = 350.0
    min_rep_frames: int = 4
    max_lost_tracking_frames: int = 15

    def __post_init__(self) -> None:
        _validate_cycle_thresholds(
            start_min=self.top_enter_elbow_angle,
            flex_max=self.descent_enter_elbow_angle,
            peak_max=self.bottom_enter_elbow_angle,
            peak_exit_min=self.bottom_exit_elbow_angle,
            min_rep_duration_ms=self.min_rep_duration_ms,
            min_rep_frames=self.min_rep_frames,
        )


@dataclass(frozen=True)
class ShoulderCounterThresholds:
    """Configurable hysteresis thresholds for front-view overhead shoulder press counting."""

    rack_enter_abduction_angle: float = 112.0
    press_enter_abduction_angle: float = 118.0
    overhead_enter_abduction_angle: float = 135.0
    overhead_exit_abduction_angle: float = 127.0
    reversal_hysteresis_deg: float = 8.0
    min_rep_duration_ms: float = 350.0
    min_rep_frames: int = 4
    max_lost_tracking_frames: int = 15


@dataclass(frozen=True)
class AbsCounterThresholds:
    """Configurable hysteresis thresholds for front-view standing side-bend abs counting."""

    neutral_enter_inclination_deg: float = 9.0
    bend_enter_inclination_deg: float = 10.5
    peak_enter_inclination_deg: float = 14.0
    peak_exit_inclination_deg: float = 12.0
    reversal_hysteresis_deg: float = 3.5
    min_rep_duration_ms: float = 350.0
    min_rep_frames: int = 4
    max_lost_tracking_frames: int = 15


def _validate_cycle_thresholds(
    start_min: float,
    flex_max: float,
    peak_max: float,
    peak_exit_min: float,
    min_rep_duration_ms: float,
    min_rep_frames: int,
) -> None:
    if flex_max >= start_min:
        raise ValueError("Entry flexion threshold must be smaller than start-position threshold.")
    if peak_max >= peak_exit_min:
        raise ValueError("Peak entry threshold must be smaller than peak exit threshold.")
    if min_rep_duration_ms < 0:
        raise ValueError("min_rep_duration_ms must be non-negative.")
    if min_rep_frames < 1:
        raise ValueError("min_rep_frames must be at least 1.")


@dataclass(frozen=True)
class RepetitionStatus:
    """Repetition state returned by a repetition counter on each processed frame."""

    phase: ExercisePhase
    successful_reps: int
    rep_form_valid: bool
    rep_just_completed: bool
    depth_reached: bool
    rejection_reason: Optional[str] = None
    left_reps: int = 0
    right_reps: int = 0
    left_phase: Optional[ExercisePhase] = None
    right_phase: Optional[ExercisePhase] = None
    active_arm: Optional[str] = None
    total_detected_cycles: int = 0
    invalid_attempts: int = 0


class RepetitionCounter(ABC):
    """Abstract interface for exercise repetition counters."""

    @abstractmethod
    def update_assessment(
        self,
        posture_assessment: PostureAssessment,
        timestamp_ms: Optional[int] = None,
    ) -> RepetitionStatus:
        """Advance repetition state directly from a PostureAssessment."""

    @abstractmethod
    def reset(self) -> None:
        """Reset repetition counter and movement state."""


@dataclass(frozen=True)
class _CycleConfig:
    """Parameterized 5-phase flexion/extension state machine configuration."""

    start_phase: ExercisePhase
    flex_phase: ExercisePhase
    peak_phase: ExercisePhase
    return_phase: ExercisePhase
    completed_phase: ExercisePhase
    start_enter_primary_min: float
    flex_enter_primary_max: float
    peak_enter_primary_max: float
    peak_exit_primary_min: float
    reversal_hysteresis_deg: float
    min_rep_duration_ms: float
    min_rep_frames: int
    max_lost_tracking_frames: int
    incomplete_reason: str
    start_enter_secondary_min: Optional[float] = None
    flex_enter_secondary_max: Optional[float] = None
    peak_enter_secondary_max: Optional[float] = None


class _AngleCycleRepetitionCounter(RepetitionCounter):
    """Shared 5-phase repetition state machine parameterized by exercise thresholds."""

    def __init__(self, config: _CycleConfig) -> None:
        self._cfg = config
        self._phase: ExercisePhase = config.start_phase
        self._successful_reps: int = 0
        self._rep_form_valid: bool = True
        self._depth_reached: bool = False
        self._rejection_reason: Optional[str] = None

        self._started_from_start_pose: bool = False
        self._min_primary_in_rep: Optional[float] = None
        self._rep_start_time_ms: Optional[float] = None
        self._frames_in_rep: int = 0
        self._lost_tracking_frames: int = 0

    @property
    def successful_reps(self) -> int:
        """Return total successful repetitions counted so far."""
        return self._successful_reps

    def reset(self) -> None:
        """Reset all movement phases and repetition counts back to zero."""
        self._phase = self._cfg.start_phase
        self._successful_reps = 0
        self._rep_form_valid = True
        self._depth_reached = False
        self._rejection_reason = None
        self._started_from_start_pose = False
        self._min_primary_in_rep = None
        self._rep_start_time_ms = None
        self._frames_in_rep = 0
        self._lost_tracking_frames = 0

    def _step(
        self,
        primary_angle: Optional[float],
        secondary_angle: Optional[float],
        posture_assessment: PostureAssessment,
        landmarks_valid: Optional[bool] = None,
        timestamp_ms: Optional[int] = None,
    ) -> RepetitionStatus:
        """Advance the 5-phase state machine for one frame."""
        effective_valid = (
            posture_assessment.landmarks_reliable
            if landmarks_valid is None
            else bool(landmarks_valid)
        )
        primary_ok = primary_angle is not None and math.isfinite(primary_angle)
        requires_secondary = any(
            v is not None
            for v in (
                self._cfg.start_enter_secondary_min,
                self._cfg.flex_enter_secondary_max,
                self._cfg.peak_enter_secondary_max,
            )
        )
        secondary_ok = (not requires_secondary) or (
            secondary_angle is not None and math.isfinite(secondary_angle)
        )

        if (
            not effective_valid
            or posture_assessment.posture_status == PostureStatus.UNCERTAIN
            or not primary_ok
            or not secondary_ok
        ):
            return self._handle_lost_tracking()

        assert primary_angle is not None
        self._lost_tracking_frames = 0
        now_ms = float(timestamp_ms) if timestamp_ms is not None else time.monotonic() * 1000.0

        if self._phase == self._cfg.completed_phase:
            self._phase = self._cfg.start_phase
            self._started_from_start_pose = True

        if self._phase == self._cfg.start_phase:
            return self._process_start(primary_angle, secondary_angle, posture_assessment, now_ms)

        self._frames_in_rep += 1
        if self._min_primary_in_rep is None or primary_angle < self._min_primary_in_rep:
            self._min_primary_in_rep = primary_angle

        if posture_assessment.posture_status == PostureStatus.INCORRECT:
            self._rep_form_valid = False
            if posture_assessment.detected_form_issue:
                self._rejection_reason = posture_assessment.detected_form_issue

        if self._phase == self._cfg.flex_phase:
            return self._process_flex(primary_angle, secondary_angle, posture_assessment)

        if self._phase == self._cfg.peak_phase:
            return self._process_peak(primary_angle)

        if self._phase == self._cfg.return_phase:
            return self._process_return(
                primary_angle, secondary_angle, posture_assessment, now_ms
            )

        return self._build_status(rep_just_completed=False)

    def _is_at_start_pose(self, primary: float, secondary: Optional[float]) -> bool:
        if primary < self._cfg.start_enter_primary_min:
            return False
        if self._cfg.start_enter_secondary_min is not None:
            return secondary is not None and secondary >= self._cfg.start_enter_secondary_min
        return True

    def _is_entering_flex(self, primary: float, secondary: Optional[float]) -> bool:
        if primary > self._cfg.flex_enter_primary_max:
            return False
        if self._cfg.flex_enter_secondary_max is not None:
            return secondary is not None and secondary <= self._cfg.flex_enter_secondary_max
        return True

    def _is_at_peak(
        self,
        primary: float,
        secondary: Optional[float],
        posture_assessment: PostureAssessment,
    ) -> bool:
        if posture_assessment.depth_reached:
            return True
        if primary > self._cfg.peak_enter_primary_max:
            return False
        if self._cfg.peak_enter_secondary_max is not None:
            return secondary is not None and secondary <= self._cfg.peak_enter_secondary_max
        return True

    def _process_start(
        self,
        primary_angle: float,
        secondary_angle: Optional[float],
        posture_assessment: PostureAssessment,
        now_ms: float,
    ) -> RepetitionStatus:
        if self._is_at_start_pose(primary_angle, secondary_angle):
            self._started_from_start_pose = True
            return self._build_status(rep_just_completed=False)

        if self._started_from_start_pose and self._is_entering_flex(
            primary_angle, secondary_angle
        ):
            self._rep_form_valid = posture_assessment.posture_status != PostureStatus.INCORRECT
            self._depth_reached = False
            self._rejection_reason = (
                posture_assessment.detected_form_issue if not self._rep_form_valid else None
            )
            self._min_primary_in_rep = primary_angle
            self._rep_start_time_ms = now_ms
            self._frames_in_rep = 1
            self._phase = self._cfg.flex_phase

        return self._build_status(rep_just_completed=False)

    def _process_flex(
        self,
        primary_angle: float,
        secondary_angle: Optional[float],
        posture_assessment: PostureAssessment,
    ) -> RepetitionStatus:
        if self._is_at_peak(primary_angle, secondary_angle, posture_assessment):
            self._depth_reached = True
            self._phase = self._cfg.peak_phase
            return self._build_status(rep_just_completed=False)

        if self._is_at_start_pose(primary_angle, secondary_angle):
            self._rep_form_valid = False
            self._rejection_reason = self._rejection_reason or self._cfg.incomplete_reason
            self._finish_failed_attempt()
            return self._build_status(rep_just_completed=False)

        return self._build_status(rep_just_completed=False)

    def _process_peak(self, primary_angle: float) -> RepetitionStatus:
        min_primary = (
            self._min_primary_in_rep if self._min_primary_in_rep is not None else primary_angle
        )
        exited_peak = (
            primary_angle >= self._cfg.peak_exit_primary_min
            and (primary_angle - min_primary) >= self._cfg.reversal_hysteresis_deg
        )
        if exited_peak:
            self._phase = self._cfg.return_phase
        return self._build_status(rep_just_completed=False)

    def _process_return(
        self,
        primary_angle: float,
        secondary_angle: Optional[float],
        posture_assessment: PostureAssessment,
        now_ms: float,
    ) -> RepetitionStatus:
        if not self._is_at_start_pose(primary_angle, secondary_angle):
            return self._build_status(rep_just_completed=False)

        if posture_assessment.cycle_form_status == PostureStatus.INCORRECT:
            self._rep_form_valid = False
            self._rejection_reason = "Trained model classified form as INCORRECT"
        elif posture_assessment.cycle_form_status == PostureStatus.UNCERTAIN:
            self._rep_form_valid = False
            self._rejection_reason = "Uncertain landmark sequence"

        elapsed_ms = (
            now_ms - self._rep_start_time_ms if self._rep_start_time_ms is not None else 0.0
        )
        duration_ok = elapsed_ms >= self._cfg.min_rep_duration_ms
        frames_ok = self._frames_in_rep >= self._cfg.min_rep_frames

        if self._depth_reached and self._rep_form_valid and duration_ok and frames_ok:
            self._successful_reps += 1
            self._phase = self._cfg.completed_phase
            self._reset_rep_tracking_only()
            return self._build_status(rep_just_completed=True)

        if not self._depth_reached and self._rejection_reason is None:
            self._rejection_reason = self._cfg.incomplete_reason
        elif (not duration_ok or not frames_ok) and self._rejection_reason is None:
            self._rejection_reason = "Movement too fast or unstable"
        elif not self._rep_form_valid and self._rejection_reason is None:
            self._rejection_reason = "Incorrect posture during repetition"

        self._rep_form_valid = False
        self._finish_failed_attempt()
        return self._build_status(rep_just_completed=False)

    def _handle_lost_tracking(self) -> RepetitionStatus:
        self._lost_tracking_frames += 1
        if (
            self._phase != self._cfg.start_phase
            and self._lost_tracking_frames > self._cfg.max_lost_tracking_frames
        ):
            self._phase = self._cfg.start_phase
            self._started_from_start_pose = False
            self._depth_reached = False
            self._rejection_reason = None
            self._reset_rep_tracking_only()

        return self._build_status(rep_just_completed=False)

    def _finish_failed_attempt(self) -> None:
        self._phase = self._cfg.start_phase
        self._started_from_start_pose = True
        self._depth_reached = False
        self._reset_rep_tracking_only()

    def _reset_rep_tracking_only(self) -> None:
        self._min_primary_in_rep = None
        self._rep_start_time_ms = None
        self._frames_in_rep = 0

    def _build_status(self, rep_just_completed: bool) -> RepetitionStatus:
        return RepetitionStatus(
            phase=self._phase,
            successful_reps=self._successful_reps,
            rep_form_valid=self._rep_form_valid,
            rep_just_completed=rep_just_completed,
            depth_reached=self._depth_reached,
            rejection_reason=self._rejection_reason,
        )


class SquatRepetitionCounter(_AngleCycleRepetitionCounter):
    """State-machine squat repetition counter with form gating and hysteresis."""

    def __init__(self, thresholds: Optional[SquatCounterThresholds] = None) -> None:
        self.thresholds = thresholds or SquatCounterThresholds()
        super().__init__(
            _CycleConfig(
                start_phase=SquatPhase.STANDING,
                flex_phase=SquatPhase.DESCENDING,
                peak_phase=SquatPhase.BOTTOM,
                return_phase=SquatPhase.ASCENDING,
                completed_phase=SquatPhase.COMPLETED,
                start_enter_primary_min=self.thresholds.standing_enter_knee_angle,
                start_enter_secondary_min=self.thresholds.standing_enter_hip_angle,
                flex_enter_primary_max=self.thresholds.descent_enter_knee_angle,
                flex_enter_secondary_max=self.thresholds.descent_enter_hip_angle,
                peak_enter_primary_max=self.thresholds.bottom_enter_knee_angle,
                peak_enter_secondary_max=self.thresholds.bottom_enter_hip_angle,
                peak_exit_primary_min=self.thresholds.bottom_exit_knee_angle,
                reversal_hysteresis_deg=self.thresholds.ascent_reversal_hysteresis_deg,
                min_rep_duration_ms=self.thresholds.min_rep_duration_ms,
                min_rep_frames=self.thresholds.min_rep_frames,
                max_lost_tracking_frames=self.thresholds.max_lost_tracking_frames,
                incomplete_reason="Insufficient squat depth",
            )
        )

    def update(
        self,
        knee_angle: Optional[float],
        hip_angle: Optional[float],
        posture_assessment: PostureAssessment,
        landmarks_valid: Optional[bool] = None,
        timestamp_ms: Optional[int] = None,
    ) -> RepetitionStatus:
        """Process one frame of squat knee/hip angles and posture assessment."""
        return self._step(
            primary_angle=knee_angle,
            secondary_angle=hip_angle,
            posture_assessment=posture_assessment,
            landmarks_valid=landmarks_valid,
            timestamp_ms=timestamp_ms,
        )

    def update_assessment(
        self,
        posture_assessment: PostureAssessment,
        timestamp_ms: Optional[int] = None,
    ) -> RepetitionStatus:
        """Process one frame directly from a PostureAssessment."""
        return self.update(
            knee_angle=posture_assessment.knee_angle,
            hip_angle=posture_assessment.hip_angle,
            posture_assessment=posture_assessment,
            landmarks_valid=posture_assessment.landmarks_reliable,
            timestamp_ms=timestamp_ms,
        )


class _SingleArmCurlCounter(_AngleCycleRepetitionCounter):
    """Independent 5-phase repetition tracker for one arm ('LEFT' or 'RIGHT')."""

    def __init__(self, arm: str, thresholds: BicepCurlCounterThresholds) -> None:
        self.arm = arm
        self.thresholds = thresholds
        super().__init__(
            _CycleConfig(
                start_phase=CurlPhase.EXTENDED,
                flex_phase=CurlPhase.CURLING,
                peak_phase=CurlPhase.PEAK,
                return_phase=CurlPhase.LOWERING,
                completed_phase=CurlPhase.COMPLETED,
                start_enter_primary_min=thresholds.extended_enter_elbow_angle,
                flex_enter_primary_max=thresholds.curl_enter_elbow_angle,
                peak_enter_primary_max=thresholds.peak_enter_elbow_angle,
                peak_exit_primary_min=thresholds.peak_exit_elbow_angle,
                reversal_hysteresis_deg=thresholds.lowering_reversal_hysteresis_deg,
                min_rep_duration_ms=thresholds.min_rep_duration_ms,
                min_rep_frames=thresholds.min_rep_frames,
                max_lost_tracking_frames=thresholds.max_lost_tracking_frames,
                incomplete_reason="Incomplete curl range of motion",
            )
        )
        self._max_elbow_in_rep: Optional[float] = None
        self.total_detected_cycles: int = 0
        self.invalid_attempts: int = 0
        self.events: List[dict] = []

    def reset(self) -> None:
        super().reset()
        self._max_elbow_in_rep = None
        self.total_detected_cycles = 0
        self.invalid_attempts = 0
        self.events.clear()

    def update_assessment(
        self,
        posture_assessment: PostureAssessment,
        timestamp_ms: Optional[int] = None,
    ) -> RepetitionStatus:
        elbow = (
            posture_assessment.left_elbow_angle
            if self.arm == "LEFT"
            else posture_assessment.right_elbow_angle
        )
        upper = (
            posture_assessment.left_upper_arm_angle
            if self.arm == "LEFT"
            else posture_assessment.right_upper_arm_angle
        )
        valid = (
            posture_assessment.left_arm_valid
            if self.arm == "LEFT"
            else posture_assessment.right_arm_valid
        )
        return self.step_arm(elbow, upper, posture_assessment, valid, timestamp_ms)

    def step_arm(
        self,
        elbow_angle: Optional[float],
        upper_arm_angle: Optional[float],
        posture_assessment: PostureAssessment,
        arm_valid: bool,
        timestamp_ms: Optional[int],
    ) -> RepetitionStatus:
        prev_phase = self._phase
        rep_start_ts = self._rep_start_time_ms
        if elbow_angle is not None and math.isfinite(elbow_angle):
            if prev_phase in (CurlPhase.EXTENDED, CurlPhase.COMPLETED):
                self._max_elbow_in_rep = elbow_angle
            elif self._max_elbow_in_rep is None or elbow_angle > self._max_elbow_in_rep:
                self._max_elbow_in_rep = elbow_angle

        min_before = self._min_primary_in_rep
        max_before = self._max_elbow_in_rep
        status = self._step(
            primary_angle=elbow_angle,
            secondary_angle=upper_arm_angle,
            posture_assessment=posture_assessment,
            landmarks_valid=arm_valid,
            timestamp_ms=timestamp_ms,
        )

        # Enforce minimum elbow angular range check on completion
        now_ms = float(timestamp_ms) if timestamp_ms is not None else time.monotonic() * 1000.0
        if status.rep_just_completed:
            rom = (
                (max_before - min_before)
                if (max_before is not None and min_before is not None)
                else 180.0
            )
            if rom < self.thresholds.min_rom_deg:
                # Undo premature increment if ROM was insufficient
                self._successful_reps = max(0, self._successful_reps - 1)
                self._rep_form_valid = False
                self._rejection_reason = "Insufficient elbow range of motion"
                self._finish_failed_attempt()
                self.invalid_attempts += 1
                self.total_detected_cycles += 1
                self.events.append(
                    {
                        "arm": self.arm,
                        "start_ms": int(rep_start_ts or now_ms),
                        "end_ms": int(now_ms),
                        "min_elbow": round(float(min_before or 0.0), 2),
                        "max_elbow": round(float(max_before or 0.0), 2),
                        "valid": False,
                        "rejection_reason": self._rejection_reason,
                    }
                )
                return self._build_status(rep_just_completed=False)

            self.total_detected_cycles += 1
            self.events.append(
                {
                    "arm": self.arm,
                    "start_ms": int(rep_start_ts or now_ms),
                    "end_ms": int(now_ms),
                    "min_elbow": round(float(min_before or 0.0), 2),
                    "max_elbow": round(float(max_before or 0.0), 2),
                    "valid": True,
                    "rejection_reason": None,
                }
            )
        elif prev_phase in (CurlPhase.CURLING, CurlPhase.PEAK, CurlPhase.LOWERING) and self._phase == CurlPhase.EXTENDED and self._started_from_start_pose:
            # Returned to EXTENDED without a valid increment (failed/incomplete/rejected rep)
            self.invalid_attempts += 1
            if prev_phase == CurlPhase.LOWERING:
                self.total_detected_cycles += 1
            self.events.append(
                {
                    "arm": self.arm,
                    "start_ms": int(rep_start_ts or now_ms),
                    "end_ms": int(now_ms),
                    "min_elbow": round(float(min_before or 0.0), 2),
                    "max_elbow": round(float(max_before or 0.0), 2),
                    "valid": False,
                    "rejection_reason": self._rejection_reason,
                }
            )

        return status


class BicepCurlRepetitionCounter(RepetitionCounter):
    """Independent left/right arm bicep curl repetition counter for alternating curls."""

    def __init__(self, thresholds: Optional[BicepCurlCounterThresholds] = None) -> None:
        self.thresholds = thresholds or BicepCurlCounterThresholds()
        self._arms: Dict[str, _SingleArmCurlCounter] = {
            "LEFT": _SingleArmCurlCounter("LEFT", self.thresholds),
            "RIGHT": _SingleArmCurlCounter("RIGHT", self.thresholds),
        }
        self._last_active_arm: Optional[str] = None

    @property
    def left_reps(self) -> int:
        return self._arms["LEFT"].successful_reps

    @property
    def right_reps(self) -> int:
        return self._arms["RIGHT"].successful_reps

    @property
    def successful_reps(self) -> int:
        return self.left_reps + self.right_reps

    @property
    def total_detected_cycles(self) -> int:
        return self._arms["LEFT"].total_detected_cycles + self._arms["RIGHT"].total_detected_cycles

    @property
    def invalid_attempts(self) -> int:
        return self._arms["LEFT"].invalid_attempts + self._arms["RIGHT"].invalid_attempts

    @property
    def detected_events(self) -> List[dict]:
        events = self._arms["LEFT"].events + self._arms["RIGHT"].events
        return sorted(events, key=lambda e: e["start_ms"])

    def reset(self) -> None:
        """Reset left, right, and combined repetition counts and phases."""
        for tracker in self._arms.values():
            tracker.reset()
        self._last_active_arm = None

    def update(
        self,
        elbow_angle: Optional[float],
        upper_arm_angle: Optional[float],
        posture_assessment: PostureAssessment,
        landmarks_valid: Optional[bool] = None,
        timestamp_ms: Optional[int] = None,
    ) -> RepetitionStatus:
        """Single-arm compatibility wrapper delegating to the active side tracker."""
        side = posture_assessment.active_side or "RIGHT"
        valid = posture_assessment.landmarks_reliable if landmarks_valid is None else bool(landmarks_valid)
        st = self._arms[side].step_arm(
            elbow_angle=elbow_angle,
            upper_arm_angle=upper_arm_angle,
            posture_assessment=posture_assessment,
            arm_valid=valid,
            timestamp_ms=timestamp_ms,
        )
        other = "RIGHT" if side == "LEFT" else "LEFT"
        return RepetitionStatus(
            phase=st.phase,
            successful_reps=self.successful_reps,
            rep_form_valid=st.rep_form_valid,
            rep_just_completed=st.rep_just_completed,
            depth_reached=st.depth_reached,
            rejection_reason=st.rejection_reason,
            left_reps=self.left_reps,
            right_reps=self.right_reps,
            left_phase=self._arms["LEFT"]._phase,
            right_phase=self._arms["RIGHT"]._phase,
            active_arm=side,
            total_detected_cycles=self.total_detected_cycles,
            invalid_attempts=self.invalid_attempts,
        )

    def update_assessment(
        self,
        posture_assessment: PostureAssessment,
        timestamp_ms: Optional[int] = None,
    ) -> RepetitionStatus:
        """Update LEFT and RIGHT arm trackers independently from PostureAssessment."""
        has_bilateral = (
            posture_assessment.left_elbow_angle is not None
            or posture_assessment.right_elbow_angle is not None
        )
        if not has_bilateral:
            return self.update(
                elbow_angle=posture_assessment.elbow_angle,
                upper_arm_angle=posture_assessment.upper_arm_angle,
                posture_assessment=posture_assessment,
                landmarks_valid=posture_assessment.landmarks_reliable,
                timestamp_ms=timestamp_ms,
            )

        left_st = self._arms["LEFT"].step_arm(
            elbow_angle=posture_assessment.left_elbow_angle,
            upper_arm_angle=posture_assessment.left_upper_arm_angle,
            posture_assessment=posture_assessment,
            arm_valid=posture_assessment.left_arm_valid,
            timestamp_ms=timestamp_ms,
        )
        right_st = self._arms["RIGHT"].step_arm(
            elbow_angle=posture_assessment.right_elbow_angle,
            upper_arm_angle=posture_assessment.right_upper_arm_angle,
            posture_assessment=posture_assessment,
            arm_valid=posture_assessment.right_arm_valid,
            timestamp_ms=timestamp_ms,
        )

        # Choose display phase/status without interfering with either arm's state
        if left_st.rep_just_completed:
            primary_st, active_arm = left_st, "LEFT"
        elif right_st.rep_just_completed:
            primary_st, active_arm = right_st, "RIGHT"
        elif left_st.phase != CurlPhase.EXTENDED and right_st.phase == CurlPhase.EXTENDED:
            primary_st, active_arm = left_st, "LEFT"
        elif right_st.phase != CurlPhase.EXTENDED and left_st.phase == CurlPhase.EXTENDED:
            primary_st, active_arm = right_st, "RIGHT"
        elif posture_assessment.active_side in ("LEFT", "RIGHT"):
            active_arm = posture_assessment.active_side
            primary_st = left_st if active_arm == "LEFT" else right_st
        else:
            active_arm = self._last_active_arm or "RIGHT"
            primary_st = left_st if active_arm == "LEFT" else right_st

        self._last_active_arm = active_arm
        return RepetitionStatus(
            phase=primary_st.phase,
            successful_reps=self.successful_reps,
            rep_form_valid=(left_st.rep_form_valid and right_st.rep_form_valid),
            rep_just_completed=(left_st.rep_just_completed or right_st.rep_just_completed),
            depth_reached=(left_st.depth_reached or right_st.depth_reached),
            rejection_reason=left_st.rejection_reason or right_st.rejection_reason,
            left_reps=self.left_reps,
            right_reps=self.right_reps,
            left_phase=left_st.phase,
            right_phase=right_st.phase,
            active_arm=active_arm,
            total_detected_cycles=self.total_detected_cycles,
            invalid_attempts=self.invalid_attempts,
        )


class PushUpRepetitionCounter(_AngleCycleRepetitionCounter):
    """State-machine push-up repetition counter with plank alignment and depth gating."""

    def __init__(self, thresholds: Optional[PushUpCounterThresholds] = None) -> None:
        self.thresholds = thresholds or PushUpCounterThresholds()
        super().__init__(
            _CycleConfig(
                start_phase=PushUpPhase.TOP_PLANK,
                flex_phase=PushUpPhase.DESCENDING,
                peak_phase=PushUpPhase.BOTTOM,
                return_phase=PushUpPhase.ASCENDING,
                completed_phase=PushUpPhase.COMPLETED,
                start_enter_primary_min=self.thresholds.top_enter_elbow_angle,
                start_enter_secondary_min=self.thresholds.top_enter_alignment_angle,
                flex_enter_primary_max=self.thresholds.descent_enter_elbow_angle,
                peak_enter_primary_max=self.thresholds.bottom_enter_elbow_angle,
                peak_exit_primary_min=self.thresholds.bottom_exit_elbow_angle,
                reversal_hysteresis_deg=self.thresholds.ascent_reversal_hysteresis_deg,
                min_rep_duration_ms=self.thresholds.min_rep_duration_ms,
                min_rep_frames=self.thresholds.min_rep_frames,
                max_lost_tracking_frames=self.thresholds.max_lost_tracking_frames,
                incomplete_reason="Insufficient push-up depth",
            )
        )

    def update(
        self,
        elbow_angle: Optional[float],
        body_alignment_angle: Optional[float],
        posture_assessment: PostureAssessment,
        landmarks_valid: Optional[bool] = None,
        timestamp_ms: Optional[int] = None,
    ) -> RepetitionStatus:
        """Process one frame of push-up angles and posture assessment."""
        return self._step(
            primary_angle=elbow_angle,
            secondary_angle=body_alignment_angle,
            posture_assessment=posture_assessment,
            landmarks_valid=landmarks_valid,
            timestamp_ms=timestamp_ms,
        )

    def update_assessment(
        self,
        posture_assessment: PostureAssessment,
        timestamp_ms: Optional[int] = None,
    ) -> RepetitionStatus:
        """Process one frame directly from a PostureAssessment."""
        return self.update(
            elbow_angle=posture_assessment.elbow_angle,
            body_alignment_angle=posture_assessment.body_alignment_angle,
            posture_assessment=posture_assessment,
            landmarks_valid=posture_assessment.landmarks_reliable,
            timestamp_ms=timestamp_ms,
        )


class ShoulderRepetitionCounter(_AngleCycleRepetitionCounter):
    """State-machine repetition counter for overhead dumbbell shoulder press."""

    def __init__(self, thresholds: Optional[ShoulderCounterThresholds] = None) -> None:
        self.thresholds = thresholds or ShoulderCounterThresholds()
        super().__init__(
            _CycleConfig(
                start_phase=ShoulderPhase.RACKED,
                flex_phase=ShoulderPhase.PRESSING,
                peak_phase=ShoulderPhase.OVERHEAD,
                return_phase=ShoulderPhase.LOWERING,
                completed_phase=ShoulderPhase.COMPLETED,
                start_enter_primary_min=180.0 - self.thresholds.rack_enter_abduction_angle,
                flex_enter_primary_max=180.0 - self.thresholds.press_enter_abduction_angle,
                peak_enter_primary_max=180.0 - self.thresholds.overhead_enter_abduction_angle,
                peak_exit_primary_min=180.0 - self.thresholds.overhead_exit_abduction_angle,
                reversal_hysteresis_deg=self.thresholds.reversal_hysteresis_deg,
                min_rep_duration_ms=self.thresholds.min_rep_duration_ms,
                min_rep_frames=self.thresholds.min_rep_frames,
                max_lost_tracking_frames=self.thresholds.max_lost_tracking_frames,
                incomplete_reason="Press higher for full shoulder lockout",
            )
        )

    def update_assessment(
        self,
        posture_assessment: PostureAssessment,
        timestamp_ms: Optional[int] = None,
    ) -> RepetitionStatus:
        """Advance cycle using inverted shoulder abduction (LOW->HIGH->LOW mapped cleanly)."""
        inv_abd = (
            180.0 - posture_assessment.primary_angle
            if posture_assessment.primary_angle is not None and math.isfinite(posture_assessment.primary_angle)
            else None
        )
        return self._step(
            primary_angle=inv_abd,
            secondary_angle=posture_assessment.secondary_angle,
            posture_assessment=posture_assessment,
            landmarks_valid=posture_assessment.landmarks_reliable,
            timestamp_ms=timestamp_ms,
        )


class AbsRepetitionCounter(_AngleCycleRepetitionCounter):
    """State-machine repetition counter for standing oblique side-bends."""

    def __init__(self, thresholds: Optional[AbsCounterThresholds] = None) -> None:
        self.thresholds = thresholds or AbsCounterThresholds()
        super().__init__(
            _CycleConfig(
                start_phase=AbsPhase.NEUTRAL,
                flex_phase=AbsPhase.BENDING,
                peak_phase=AbsPhase.PEAK_BEND,
                return_phase=AbsPhase.RETURNING,
                completed_phase=AbsPhase.COMPLETED,
                start_enter_primary_min=90.0 - self.thresholds.neutral_enter_inclination_deg,
                flex_enter_primary_max=90.0 - self.thresholds.bend_enter_inclination_deg,
                peak_enter_primary_max=90.0 - self.thresholds.peak_enter_inclination_deg,
                peak_exit_primary_min=90.0 - self.thresholds.peak_exit_inclination_deg,
                reversal_hysteresis_deg=self.thresholds.reversal_hysteresis_deg,
                min_rep_duration_ms=self.thresholds.min_rep_duration_ms,
                min_rep_frames=self.thresholds.min_rep_frames,
                max_lost_tracking_frames=self.thresholds.max_lost_tracking_frames,
                incomplete_reason="Bend deeper to engage obliques",
            )
        )

    def update_assessment(
        self,
        posture_assessment: PostureAssessment,
        timestamp_ms: Optional[int] = None,
    ) -> RepetitionStatus:
        """Advance cycle using inverted lateral trunk inclination (LOW->HIGH->LOW mapped cleanly)."""
        inv_inc = (
            90.0 - posture_assessment.primary_angle
            if posture_assessment.primary_angle is not None and math.isfinite(posture_assessment.primary_angle)
            else None
        )
        return self._step(
            primary_angle=inv_inc,
            secondary_angle=posture_assessment.secondary_angle,
            posture_assessment=posture_assessment,
            landmarks_valid=posture_assessment.landmarks_reliable,
            timestamp_ms=timestamp_ms,
        )
