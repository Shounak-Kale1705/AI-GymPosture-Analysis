"""Main entry point for the AI-Based Gym Posture Correction and Repetition Counting System."""

from __future__ import annotations

import sys
import time
from typing import Any, Optional

import cv2

from camera import Camera, CameraError
from pose_estimation import PoseEstimationError, PoseEstimator
from posture_analysis import (
    AbsPostureAnalyzer,
    BicepCurlPostureAnalyzer,
    ExerciseFormAnalyzer,
    PushUpPostureAnalyzer,
    ShoulderPostureAnalyzer,
    SquatPostureAnalyzer,
)
from repetition_counter import (
    AbsRepetitionCounter,
    BicepCurlRepetitionCounter,
    PushUpRepetitionCounter,
    RepetitionCounter,
    ShoulderRepetitionCounter,
    SquatRepetitionCounter,
)
from visualization import PostureVisualizer


WINDOW_TITLE = "AI Gym Posture Correction & Repetition Counter"
MAX_CONSECUTIVE_FRAME_FAILURES = 30
EXERCISE_ORDER: tuple[str, ...] = ("SQUAT", "BICEP CURL", "PUSH-UP", "SHOULDERS", "ABS")
EXERCISE_KEY_MAP: dict[int, str] = {
    ord("1"): "SQUAT",
    ord("2"): "BICEP CURL",
    ord("3"): "PUSH-UP",
    ord("4"): "SHOULDERS",
    ord("5"): "ABS",
}


def create_exercise_components(
    exercise_name: str = "SQUAT",
) -> tuple[ExerciseFormAnalyzer, RepetitionCounter, PostureVisualizer]:
    """Instantiate analyzer, counter, and visualizer for the selected exercise."""
    normalized = exercise_name.strip().upper()
    if normalized in ("SQUAT", "SQUATS"):
        return (
            SquatPostureAnalyzer(),
            SquatRepetitionCounter(),
            PostureVisualizer(exercise_name="SQUAT"),
        )
    if normalized in ("BICEP CURL", "BICEP CURLS"):
        return (
            BicepCurlPostureAnalyzer(),
            BicepCurlRepetitionCounter(),
            PostureVisualizer(exercise_name="BICEP CURL"),
        )
    if normalized in ("PUSH-UP", "PUSH-UPS", "PUSHUP", "PUSHUPS"):
        return (
            PushUpPostureAnalyzer(),
            PushUpRepetitionCounter(),
            PostureVisualizer(exercise_name="PUSH-UP"),
        )
    if normalized in ("SHOULDERS", "SHOULDER", "SHOULDER PRESS"):
        return (
            ShoulderPostureAnalyzer(),
            ShoulderRepetitionCounter(),
            PostureVisualizer(exercise_name="SHOULDERS"),
        )
    if normalized in ("ABS", "AB", "SIDE BEND", "SIDE BENDS"):
        return (
            AbsPostureAnalyzer(),
            AbsRepetitionCounter(),
            PostureVisualizer(exercise_name="ABS"),
        )
    raise ValueError(
        f"Unsupported exercise '{exercise_name}'. Supported: SQUAT, BICEP CURL, PUSH-UP, SHOULDERS, ABS."
    )


def run_application(camera_index: int = 0, exercise_name: str = "SQUAT") -> int:
    """Run the real-time webcam posture correction and repetition counting loop."""
    camera: Optional[Camera] = None
    pose_estimator: Optional[PoseEstimator] = None

    try:
        posture_analyzer, rep_counter, visualizer = create_exercise_components(
            exercise_name
        )
        if hasattr(posture_analyzer, "model_load_status"):
            print(f"[{exercise_name}] {posture_analyzer.model_load_status}")

        camera = Camera(camera_index=camera_index)
        camera.open_camera()

        pose_estimator = PoseEstimator()

        consecutive_failures = 0
        previous_frame_time = time.perf_counter()
        smoothed_fps = 0.0
        ui_state: dict[str, Any] = {
            "visualizer": visualizer,
            "pending_action": None,
        }

        def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
            if event == cv2.EVENT_LBUTTONDOWN:
                action = ui_state["visualizer"].get_button_action(x, y)
                if action is not None:
                    ui_state["pending_action"] = action

        try:
            cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(WINDOW_TITLE, _on_mouse)
        except (AttributeError, cv2.error):
            pass

        while True:
            frame = camera.read_frame()
            if frame is None:
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FRAME_FAILURES:
                    print(
                        "Error: Webcam stopped providing frames. Exiting.",
                        file=sys.stderr,
                    )
                    return 1
                continue

            consecutive_failures = 0

            now = time.perf_counter()
            frame_dt = now - previous_frame_time
            previous_frame_time = now
            if frame_dt > 0:
                instant_fps = 1.0 / frame_dt
                smoothed_fps = (
                    instant_fps
                    if smoothed_fps == 0.0
                    else (0.85 * smoothed_fps + 0.15 * instant_fps)
                )

            pose_result = pose_estimator.detect(frame)
            assessment = posture_analyzer.analyze(pose_result)
            rep_status = rep_counter.update_assessment(
                posture_assessment=assessment,
                timestamp_ms=pose_result.timestamp_ms,
            )

            visualizer.render(
                frame=frame,
                pose_result=pose_result,
                assessment=assessment,
                rep_status=rep_status,
                fps=smoothed_fps,
            )
            ui_state["visualizer"] = visualizer
            cv2.imshow(WINDOW_TITLE, frame)

            raw_key = cv2.waitKeyEx(1) if hasattr(cv2, "waitKeyEx") else cv2.waitKey(1)
            key = raw_key & 0xFF if raw_key != -1 else -1

            pending_action = ui_state.get("pending_action")
            ui_state["pending_action"] = None

            if pending_action == "QUIT" or key in (ord("q"), ord("Q"), 27):
                break
            if pending_action == "RESET" or key in (ord("r"), ord("R")):
                rep_counter.reset()
                posture_analyzer.reset()
            else:
                selected_name: Optional[str] = None
                if pending_action in EXERCISE_ORDER:
                    selected_name = str(pending_action)
                elif key in EXERCISE_KEY_MAP:
                    selected_name = EXERCISE_KEY_MAP[key]
                elif key in (9, ord("n"), ord("N")):
                    cur_idx = (
                        EXERCISE_ORDER.index(visualizer.exercise_name)
                        if visualizer.exercise_name in EXERCISE_ORDER
                        else -1
                    )
                    selected_name = EXERCISE_ORDER[(cur_idx + 1) % len(EXERCISE_ORDER)]

                if selected_name is not None:
                    posture_analyzer, rep_counter, visualizer = create_exercise_components(
                        selected_name
                    )
                    ui_state["visualizer"] = visualizer
                    if hasattr(posture_analyzer, "model_load_status"):
                        print(f"[{selected_name}] {posture_analyzer.model_load_status}")

            try:
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

        return 0
    except (CameraError, FileNotFoundError, PoseEstimationError, ValueError) as exc:
        print(f"Application error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if camera is not None:
            camera.release_camera()
        if pose_estimator is not None:
            pose_estimator.close()
        cv2.destroyAllWindows()


def main() -> int:
    """CLI entry point."""
    return run_application(camera_index=0, exercise_name="SQUAT")


if __name__ == "__main__":
    raise SystemExit(main())
