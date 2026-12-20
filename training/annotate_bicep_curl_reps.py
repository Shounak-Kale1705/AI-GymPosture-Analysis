"""Phase 3 (Approach B) & Phase 7: Bicep Curl repetition boundary proposal and manual annotation tool."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Dict, List, Optional

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "BicepCurl" / "manifest.csv"
DEFAULT_FEATURES_DIR = PROJECT_ROOT / "data" / "processed" / "BicepCurl" / "features"
DEFAULT_ANNOTATIONS_PATH = PROJECT_ROOT / "data" / "processed" / "BicepCurl" / "rep_annotations.csv"


@dataclass
class RepAnnotationRecord:
    """Single candidate or human-verified bicep curl repetition annotation."""

    annotation_id: str
    video_id: str
    video_path: str
    participant_id: str
    rep_start_timestamp_ms: int
    rep_end_timestamp_ms: int
    active_arm: str
    min_elbow_angle: float
    max_elbow_angle: float
    form_label: str
    observed_form_issue: str
    verification_status: str
    parent_video_label: str


def _smooth_series(values: np.ndarray, valid_mask: np.ndarray, window: int = 3) -> np.ndarray:
    out = np.where(valid_mask, values, np.nan).astype(np.float64)
    n = len(out)
    half = window // 2
    smoothed = out.copy()
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        win = out[lo:hi]
        finite = win[np.isfinite(win)]
        if len(finite) > 0:
            smoothed[i] = float(np.mean(finite))
    return smoothed


def propose_arm_repetitions(
    elbow_angles: np.ndarray,
    valid_mask: np.ndarray,
    timestamps_ms: np.ndarray,
    arm: str,
    extended_min_deg: float = 135.0,
    peak_max_deg: float = 85.0,
    min_rom_deg: float = 45.0,
    min_duration_ms: int = 400,
) -> List[dict]:
    """Propose candidate curl boundaries for one arm using smoothed elbow flexion valleys."""
    smoothed = _smooth_series(elbow_angles, valid_mask, window=3)
    n = len(smoothed)
    if n < 6:
        return []

    proposals: List[dict] = []
    in_curl = False
    start_idx = 0
    min_ang = 180.0
    max_ang = 0.0
    reached_peak = False

    for i in range(n):
        ang = smoothed[i]
        if not np.isfinite(ang):
            continue

        if not in_curl:
            if ang >= extended_min_deg:
                start_idx = i
                max_ang = ang
                min_ang = ang
            elif i > 0 and np.isfinite(smoothed[i - 1]) and smoothed[i - 1] >= extended_min_deg and ang < extended_min_deg:
                in_curl = True
                start_idx = max(0, i - 1)
                max_ang = max(float(smoothed[start_idx]), float(ang))
                min_ang = float(ang)
                reached_peak = ang <= peak_max_deg
        else:
            min_ang = min(min_ang, float(ang))
            max_ang = max(max_ang, float(ang))
            if ang <= peak_max_deg:
                reached_peak = True

            if ang >= extended_min_deg:
                end_idx = i
                dur_ms = int(timestamps_ms[end_idx] - timestamps_ms[start_idx])
                rom = max_ang - min_ang
                if reached_peak and rom >= min_rom_deg and dur_ms >= min_duration_ms:
                    proposals.append(
                        {
                            "rep_start_timestamp_ms": int(timestamps_ms[start_idx]),
                            "rep_end_timestamp_ms": int(timestamps_ms[end_idx]),
                            "active_arm": arm,
                            "min_elbow_angle": round(float(min_ang), 2),
                            "max_elbow_angle": round(float(max_ang), 2),
                        }
                    )
                in_curl = False
                start_idx = i
                max_ang = float(ang)
                min_ang = float(ang)
                reached_peak = False

    return proposals


def generate_candidate_annotations(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    features_dir: Path = DEFAULT_FEATURES_DIR,
    output_csv: Path = DEFAULT_ANNOTATIONS_PATH,
    preserve_human_verified: bool = True,
) -> List[RepAnnotationRecord]:
    """Generate AUTO_PROPOSED repetition boundaries for valid front-view Bicep Curl videos.

    Existing HUMAN_VERIFIED rows in output_csv are preserved when preserve_human_verified=True.
    Note: AUTO_PROPOSED rows leave form_label blank ('UNVERIFIED') rather than fabricating
    per-repetition labels from video-level Fitness-7 annotations.
    """
    existing_verified_by_video: Dict[str, List[RepAnnotationRecord]] = {}
    if preserve_human_verified and output_csv.is_file():
        with output_csv.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("verification_status") == "HUMAN_VERIFIED":
                    rec = RepAnnotationRecord(
                        annotation_id=row["annotation_id"],
                        video_id=row["video_id"],
                        video_path=row["video_path"],
                        participant_id=row["participant_id"],
                        rep_start_timestamp_ms=int(row["rep_start_timestamp_ms"]),
                        rep_end_timestamp_ms=int(row["rep_end_timestamp_ms"]),
                        active_arm=row["active_arm"],
                        min_elbow_angle=float(row["min_elbow_angle"]),
                        max_elbow_angle=float(row["max_elbow_angle"]),
                        form_label=row["form_label"],
                        observed_form_issue=row["observed_form_issue"],
                        verification_status=row["verification_status"],
                        parent_video_label=row["parent_video_label"],
                    )
                    existing_verified_by_video.setdefault(rec.video_id, []).append(rec)

    records: List[RepAnnotationRecord] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        manifest_rows = [
            r
            for r in csv.DictReader(handle)
            if r["camera_viewpoint"] == "front" and r["validation_status"] == "VALID"
        ]

    for row in manifest_rows:
        video_path = row["full_video_path"]
        video_id = Path(video_path).stem
        if video_id in existing_verified_by_video:
            records.extend(existing_verified_by_video[video_id])
            continue

        cache_path = features_dir / f"{video_id}.npz"
        if not cache_path.is_file():
            continue

        data = np.load(cache_path, allow_pickle=False)
        ts = data["timestamps_ms"]
        l_ang = data["left_elbow_angle"]
        r_ang = data["right_elbow_angle"]
        l_mask = data["left_arm_valid"]
        r_mask = data["right_arm_valid"]

        all_props = propose_arm_repetitions(l_ang, l_mask, ts, "LEFT") + propose_arm_repetitions(
            r_ang, r_mask, ts, "RIGHT"
        )
        all_props.sort(key=lambda item: item["rep_start_timestamp_ms"])

        for idx, prop in enumerate(all_props, 1):
            records.append(
                RepAnnotationRecord(
                    annotation_id=f"{video_id}__rep_{idx:02d}",
                    video_id=video_id,
                    video_path=video_path,
                    participant_id=row["participant_id"],
                    rep_start_timestamp_ms=prop["rep_start_timestamp_ms"],
                    rep_end_timestamp_ms=prop["rep_end_timestamp_ms"],
                    active_arm=prop["active_arm"],
                    min_elbow_angle=prop["min_elbow_angle"],
                    max_elbow_angle=prop["max_elbow_angle"],
                    form_label="UNVERIFIED",
                    observed_form_issue="",
                    verification_status="AUTO_PROPOSED",
                    parent_video_label=row["form_label"],
                )
            )

    save_annotations(records, output_csv)
    return records


def save_annotations(records: List[RepAnnotationRecord], output_csv: Path = DEFAULT_ANNOTATIONS_PATH) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(RepAnnotationRecord.__dataclass_fields__.keys())
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))


def review_annotations_interactively(annotations_csv: Path = DEFAULT_ANNOTATIONS_PATH) -> None:
    """Interactive OpenCV + CLI reviewer allowing human verification and boundary edits."""
    if not annotations_csv.is_file():
        raise FileNotFoundError(f"Annotations file not found: '{annotations_csv}'.")

    with annotations_csv.open("r", newline="", encoding="utf-8") as handle:
        rows = [
            RepAnnotationRecord(
                annotation_id=r["annotation_id"],
                video_id=r["video_id"],
                video_path=r["video_path"],
                participant_id=r["participant_id"],
                rep_start_timestamp_ms=int(r["rep_start_timestamp_ms"]),
                rep_end_timestamp_ms=int(r["rep_end_timestamp_ms"]),
                active_arm=r["active_arm"],
                min_elbow_angle=float(r["min_elbow_angle"]),
                max_elbow_angle=float(r["max_elbow_angle"]),
                form_label=r["form_label"],
                observed_form_issue=r["observed_form_issue"],
                verification_status=r["verification_status"],
                parent_video_label=r["parent_video_label"],
            )
            for r in csv.DictReader(handle)
        ]

    updated: List[RepAnnotationRecord] = []
    for rec in rows:
        if rec.verification_status == "HUMAN_VERIFIED":
            updated.append(rec)
            continue

        print(
            f"\n[{rec.annotation_id}] {rec.participant_id} | Arm={rec.active_arm} | "
            f"{rec.rep_start_timestamp_ms}ms..{rec.rep_end_timestamp_ms}ms | "
            f"Parent={rec.parent_video_label}"
        )
        video_abs = PROJECT_ROOT / rec.video_path
        cap = cv2.VideoCapture(str(video_abs))
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_POS_MSEC, float(rec.rep_start_timestamp_ms))
            while cap.get(cv2.CAP_PROP_POS_MSEC) <= float(rec.rep_end_timestamp_ms):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                cv2.putText(
                    frame,
                    f"{rec.annotation_id} ({rec.active_arm})",
                    (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow("Rep Review (Press any key to step, 'q' skip video)", frame)
                if (cv2.waitKey(50) & 0xFF) == ord("q"):
                    break
            cap.release()
            cv2.destroyAllWindows()

        action = input(
            "Action: [c] CORRECT, [i] INCORRECT, [e] edit bounds/arm, [d] delete false positive, [s] save & exit: "
        ).strip().lower()
        if action == "s":
            updated.append(rec)
            idx_cur = rows.index(rec)
            updated.extend(rows[idx_cur + 1 :])
            break
        if action == "d":
            continue
        if action == "e":
            start_str = input(f"Start ms ({rec.rep_start_timestamp_ms}): ").strip()
            end_str = input(f"End ms ({rec.rep_end_timestamp_ms}): ").strip()
            arm_str = input(f"Active arm LEFT/RIGHT ({rec.active_arm}): ").strip().upper()
            if start_str:
                rec.rep_start_timestamp_ms = int(start_str)
            if end_str:
                rec.rep_end_timestamp_ms = int(end_str)
            if arm_str in ("LEFT", "RIGHT"):
                rec.active_arm = arm_str
            action = input("Form label [c] CORRECT / [i] INCORRECT: ").strip().lower()

        if action == "c":
            rec.form_label = "CORRECT"
            rec.observed_form_issue = ""
            rec.verification_status = "HUMAN_VERIFIED"
        elif action == "i":
            rec.form_label = "INCORRECT"
            rec.observed_form_issue = input("Observed issue (optional): ").strip()
            rec.verification_status = "HUMAN_VERIFIED"
        updated.append(rec)

    save_annotations(updated, annotations_csv)
    print(f"Saved {len(updated)} annotations to '{annotations_csv}'.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Bicep Curl repetition proposal & annotation utility.")
    parser.add_argument("--propose", action="store_true", help="Generate AUTO_PROPOSED candidate reps.")
    parser.add_argument("--review", action="store_true", help="Interactively review and verify rep annotations.")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS_PATH)
    args = parser.parse_args()

    if args.propose:
        recs = generate_candidate_annotations(output_csv=args.annotations)
        print(f"Generated {len(recs)} candidate repetition entries in '{args.annotations}'.")
    if args.review:
        review_annotations_interactively(annotations_csv=args.annotations)
    if not args.propose and not args.review:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
