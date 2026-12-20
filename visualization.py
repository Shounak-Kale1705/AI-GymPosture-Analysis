"""OpenCV real-time visualization for skeleton overlay, posture status, and rep count."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from pose_estimation import PoseDetectionResult
from posture_analysis import PostureAssessment, PostureStatus
from repetition_counter import RepetitionStatus


class PostureVisualizer:
    """Draws body skeleton, posture feedback, and repetition metrics onto frames."""

    _COLOR_CORRECT: Tuple[int, int, int] = (60, 210, 75)
    _COLOR_INCORRECT: Tuple[int, int, int] = (60, 60, 240)
    _COLOR_UNCERTAIN: Tuple[int, int, int] = (0, 185, 255)
    _COLOR_WHITE: Tuple[int, int, int] = (245, 245, 245)
    _COLOR_MUTED: Tuple[int, int, int] = (195, 195, 195)
    _COLOR_DARK_BG: Tuple[int, int, int] = (22, 24, 28)
    _COLOR_JOINT_DOT: Tuple[int, int, int] = (0, 240, 255)

    def __init__(self, exercise_name: str = "SQUAT") -> None:
        """Configure visualizer with the displayed exercise title."""
        self.exercise_name = exercise_name

    def render(
        self,
        frame: np.ndarray,
        pose_result: PoseDetectionResult,
        assessment: PostureAssessment,
        rep_status: RepetitionStatus,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """Draw skeleton, HUD panel, status alerts, and control hints in-place."""
        status_color = self._get_status_color(assessment.posture_status)

        if pose_result.detected:
            self._draw_skeleton(frame, pose_result, status_color)
            self._draw_joint_angles(frame, pose_result, assessment)

        self._draw_hud_panel(frame, assessment, rep_status, status_color, fps)
        self._draw_alerts(frame, pose_result, assessment, rep_status, status_color)
        self._draw_controls_footer(frame)
        return frame

    def _get_status_color(self, status: PostureStatus) -> Tuple[int, int, int]:
        if status == PostureStatus.CORRECT:
            return self._COLOR_CORRECT
        if status == PostureStatus.INCORRECT:
            return self._COLOR_INCORRECT
        return self._COLOR_UNCERTAIN

    def _draw_skeleton(
        self,
        frame: np.ndarray,
        pose_result: PoseDetectionResult,
        line_color: Tuple[int, int, int],
    ) -> None:
        """Draw pose connections and visible landmark keypoints onto the frame."""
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
                    line_color,
                    2,
                    cv2.LINE_AA,
                )

        for point in landmarks:
            if point.is_visible:
                cv2.circle(
                    frame,
                    (point.pixel_x, point.pixel_y),
                    4,
                    self._COLOR_JOINT_DOT,
                    -1,
                    cv2.LINE_AA,
                )

    def _draw_joint_angles(
        self,
        frame: np.ndarray,
        pose_result: PoseDetectionResult,
        assessment: PostureAssessment,
    ) -> None:
        """Annotate smoothed primary and secondary angles near active side joints."""
        if assessment.left_elbow_angle is not None or assessment.right_elbow_angle is not None:
            bilateral_annotations = (
                ("LEFT_ELBOW", assessment.left_elbow_angle),
                ("RIGHT_ELBOW", assessment.right_elbow_angle),
                ("LEFT_SHOULDER", assessment.left_upper_arm_angle),
                ("RIGHT_SHOULDER", assessment.right_upper_arm_angle),
            )
            for lm_name, angle_val in bilateral_annotations:
                if angle_val is None:
                    continue
                landmark_pt = pose_result.get_landmark(lm_name)
                if landmark_pt is not None and landmark_pt.is_visible:
                    self._draw_angle_tag(
                        frame,
                        f"{int(round(angle_val))} deg",
                        (landmark_pt.pixel_x + 10, landmark_pt.pixel_y),
                    )
            return

        side = assessment.active_side
        if side is None:
            return

        joint_annotations = (
            ("KNEE", assessment.knee_angle),
            ("HIP", assessment.hip_angle if assessment.hip_angle is not None else assessment.body_alignment_angle),
            ("ELBOW", assessment.elbow_angle),
            ("SHOULDER", assessment.upper_arm_angle),
        )
        for suffix, angle_val in joint_annotations:
            if angle_val is None:
                continue
            landmark_pt = pose_result.get_landmark(f"{side}_{suffix}")
            if landmark_pt is not None and landmark_pt.is_visible:
                self._draw_angle_tag(
                    frame,
                    f"{int(round(angle_val))} deg",
                    (landmark_pt.pixel_x + 10, landmark_pt.pixel_y),
                )

    def _draw_angle_tag(
        self,
        frame: np.ndarray,
        text: str,
        origin: Tuple[int, int],
    ) -> None:
        """Draw a compact, legible angle label with dark outline."""
        height, width = frame.shape[:2]
        x = max(8, min(origin[0], width - 90))
        y = max(24, min(origin[1], height - 45))
        cv2.putText(
            frame,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            self._COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )

    def _draw_hud_panel(
        self,
        frame: np.ndarray,
        assessment: PostureAssessment,
        rep_status: RepetitionStatus,
        status_color: Tuple[int, int, int],
        fps: Optional[float],
    ) -> None:
        """Render the AI GYM COACH status panel in the top-left corner."""
        frame_h, frame_w = frame.shape[:2]
        panel_x, panel_y = 12, 12
        panel_w = min(380, max(240, frame_w - 24))
        panel_h = min(225, max(160, frame_h - 60))

        roi = frame[panel_y : panel_y + panel_h, panel_x : panel_x + panel_w]
        overlay = np.full_like(roi, self._COLOR_DARK_BG)
        cv2.addWeighted(overlay, 0.72, roi, 0.28, 0, dst=roi)
        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            status_color,
            2,
        )

        # Header
        cv2.putText(
            frame,
            "AI GYM COACH",
            (panel_x + 16, panel_y + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            self._COLOR_WHITE,
            2,
            cv2.LINE_AA,
        )
        cv2.line(
            frame,
            (panel_x + 12, panel_y + 40),
            (panel_x + panel_w - 12, panel_y + 40),
            self._COLOR_MUTED,
            1,
        )

        # Exercise, posture status, and repetition count
        mode_tag = ""
        if self.exercise_name in ("SQUAT", "BICEP CURL", "PUSH-UP", "SHOULDERS", "ABS"):
            mode_tag = (
                " [TRAINED MODEL]"
                if assessment.analysis_mode == "TRAINED_MODEL"
                else " [RULE FALLBACK]"
            )
        cv2.putText(
            frame,
            f"Exercise: {self.exercise_name}{mode_tag}",
            (panel_x + 16, panel_y + 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            self._COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Posture: {assessment.posture_status.value}",
            (panel_x + 16, panel_y + 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            status_color,
            2,
            cv2.LINE_AA,
        )
        rep_text = f"Repetitions: {rep_status.successful_reps:02d}"
        if rep_status.left_phase is not None and rep_status.right_phase is not None:
            rep_text = f"{rep_text} (L:{rep_status.left_reps:02d} R:{rep_status.right_reps:02d})"
        cv2.putText(
            frame,
            rep_text,
            (panel_x + 16, panel_y + 136),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            self._COLOR_WHITE,
            2,
            cv2.LINE_AA,
        )

        # Movement phase and angle diagnostics
        phase_text = f"Phase: {rep_status.phase.value}"
        if rep_status.left_phase is not None and rep_status.right_phase is not None:
            phase_text = f"L:{rep_status.left_phase.value} | R:{rep_status.right_phase.value}"
        cv2.putText(
            frame,
            phase_text,
            (panel_x + 16, panel_y + 168),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            self._COLOR_MUTED,
            1,
            cv2.LINE_AA,
        )

        if assessment.angle_labels:
            metric_parts = [
                f"{label}:{f'{val:.0f}' if val is not None else '--'}"
                for label, val in assessment.angle_labels
            ]
        else:
            knee_text = f"{assessment.knee_angle:.0f}" if assessment.knee_angle is not None else "--"
            hip_text = f"{assessment.hip_angle:.0f}" if assessment.hip_angle is not None else "--"
            torso_text = f"{assessment.torso_angle:.0f}" if assessment.torso_angle is not None else "--"
            metric_parts = [f"Knee:{knee_text}", f"Hip:{hip_text}", f"Torso:{torso_text}"]

        metrics_line = "  ".join(metric_parts)
        if fps is not None and fps > 0:
            metrics_line = f"{metrics_line}  ({fps:.0f} FPS)"

        cv2.putText(
            frame,
            metrics_line,
            (panel_x + 16, panel_y + 198),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            self._COLOR_MUTED,
            1,
            cv2.LINE_AA,
        )

    def _draw_alerts(
        self,
        frame: np.ndarray,
        pose_result: PoseDetectionResult,
        assessment: PostureAssessment,
        rep_status: RepetitionStatus,
        status_color: Tuple[int, int, int],
    ) -> None:
        """Display prominent tracking or posture-correction banners when needed."""
        message: Optional[str] = None
        banner_color = status_color

        if not pose_result.detected:
            message = "PERSON NOT DETECTED - ADJUST POSITION"
            banner_color = self._COLOR_UNCERTAIN
        elif not assessment.landmarks_reliable:
            message = "LOW LANDMARK VISIBILITY - ADJUST POSITION"
            banner_color = self._COLOR_UNCERTAIN
        elif assessment.posture_status == PostureStatus.UNCERTAIN and assessment.detected_form_issue:
            message = assessment.detected_form_issue.upper()
            banner_color = self._COLOR_UNCERTAIN
        elif assessment.posture_status == PostureStatus.INCORRECT and assessment.detected_form_issue:
            message = f"FORM ISSUE: {assessment.detected_form_issue.upper()}"
            banner_color = self._COLOR_INCORRECT
        elif rep_status.rep_just_completed:
            message = f"GOOD REP! TOTAL: {rep_status.successful_reps:02d}"
            banner_color = self._COLOR_CORRECT
        elif not rep_status.rep_form_valid and rep_status.rejection_reason:
            message = f"REP NOT COUNTED: {rep_status.rejection_reason.upper()}"
            banner_color = self._COLOR_INCORRECT

        if message is None:
            return

        frame_h, frame_w = frame.shape[:2]
        footer_h = self._get_footer_height(frame_h)
        banner_y = max(246, frame_h - footer_h - 44)
        if frame_w <= 48 or banner_y + 38 >= frame_h - footer_h:
            return

        roi = frame[banner_y : banner_y + 38, 12 : frame_w - 12]
        overlay = np.full_like(roi, self._COLOR_DARK_BG)
        cv2.addWeighted(overlay, 0.78, roi, 0.22, 0, dst=roi)
        cv2.rectangle(frame, (12, banner_y), (frame_w - 12, banner_y + 38), banner_color, 2)
        cv2.putText(
            frame,
            message,
            (22, banner_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            banner_color,
            2,
            cv2.LINE_AA,
        )

    @staticmethod
    def _get_footer_height(frame_h: int) -> int:
        return min(88, max(68, int(frame_h * 0.17)))

    def get_button_action(self, x: int, y: int) -> Optional[str]:
        """Return the action name ('SQUAT', 'BICEP CURL', 'PUSH-UP', 'RESET', 'QUIT') at (x, y)."""
        rects = getattr(self, "_button_rects", None)
        if not rects:
            return None
        for action, (x1, y1, x2, y2) in rects.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return action
        return None

    def _draw_exercise_buttons(self, frame: np.ndarray) -> None:
        """Render clickable exercise-switch and control buttons on top-right of the window."""
        frame_h, frame_w = frame.shape[:2]
        rects: dict[str, Tuple[int, int, int, int]] = {}
        self._button_rects = rects

        if frame_w < 540 or frame_h < 280:
            return

        buttons = (
            ("SQUAT", "[1] Squats"),
            ("BICEP CURL", "[2] Bicep Curls"),
            ("PUSH-UP", "[3] Push-Ups"),
            ("SHOULDERS", "[4] Shoulders"),
            ("ABS", "[5] Abs"),
            ("RESET", "[R] Reset"),
            ("QUIT", "[Q] Quit"),
        )
        btn_w = min(176, max(132, frame_w - 414))
        btn_h = 22
        gap = 4
        x2 = frame_w - 12
        x1 = x2 - btn_w
        if x1 <= 398:
            return

        for idx, (action, label) in enumerate(buttons):
            y1 = 12 + idx * (btn_h + gap)
            y2 = y1 + btn_h
            if y2 >= frame_h - self._get_footer_height(frame_h) - 8:
                break

            is_active = action == self.exercise_name
            border_color = (
                self._COLOR_CORRECT
                if is_active
                else (self._COLOR_INCORRECT if action == "QUIT" else self._COLOR_MUTED)
            )
            roi = frame[y1:y2, x1:x2]
            overlay = np.full_like(roi, self._COLOR_DARK_BG)
            alpha = 0.86 if is_active else 0.68
            cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 2 if is_active else 1)
            cv2.putText(
                frame,
                label,
                (x1 + 10, y1 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                border_color if is_active else self._COLOR_WHITE,
                2 if is_active else 1,
                cv2.LINE_AA,
            )
            rects[action] = (x1, y1, x2, y2)

    def _draw_controls_footer(self, frame: np.ndarray) -> None:
        """Render essential exercise-switching instructions and clickable controls."""
        self._draw_exercise_buttons(frame)

        frame_h, frame_w = frame.shape[:2]
        footer_h = self._get_footer_height(frame_h)
        bar_top = max(0, frame_h - footer_h)
        roi = frame[bar_top:frame_h, 0:frame_w]
        overlay = np.full_like(roi, self._COLOR_DARK_BG)
        cv2.addWeighted(overlay, 0.78, roi, 0.22, 0, dst=roi)

        lines = (
            "Press 1 for Squats (stand sideways ~90 deg so shoulder, hip, knee, and ankle are in view).",
            "Press 2 for Bicep Curls | 4 for Shoulders | 5 for Abs (face camera; full/desk framing).",
            "Press 3 for Push-Ups (side profile on the floor).",
            "Press R to reset counters, Q to quit.",
        )
        max_text_w = max(120, frame_w - 24)
        base_scale = 0.42 if frame_w >= 800 else 0.36
        widest = max(
            cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, base_scale, 1)[0][0]
            for line in lines
        )
        font_scale = base_scale * min(1.0, float(max_text_w) / float(max(1, widest)))
        font_scale = max(0.30, font_scale)

        line_step = max(14, (footer_h - 10) // len(lines))
        start_y = bar_top + 16
        for idx, line in enumerate(lines):
            y = min(frame_h - 5, start_y + idx * line_step)
            cv2.putText(
                frame,
                line,
                (12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                self._COLOR_WHITE,
                1,
                cv2.LINE_AA,
            )
