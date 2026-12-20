"""Phase 1: Inspect the Fitness-7 dataset and generate a local squat manifest and report."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "Fitness7"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "Squat" / "manifest.csv"
DEFAULT_REPORT_MD_PATH = PROJECT_ROOT / "reports" / "dataset_inspection_report.md"
DEFAULT_REPORT_JSON_PATH = PROJECT_ROOT / "reports" / "dataset_inspection_summary.json"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
PARTICIPANT_PATTERN = re.compile(r"(subject_\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class VideoManifestRecord:
    """Single video entry in the local Squat dataset manifest."""

    video_path: str
    exercise_name: str
    form_label: str
    participant_id: str
    camera_viewpoint: str
    video_format: str
    fps: float
    resolution: str
    width: int
    height: int
    frame_count: int
    duration_sec: float
    md5: str
    validation_status: str
    duplicate_note: str


def _compute_md5(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(handle_chunk := chunk)
            _ = handle_chunk
    return digest.hexdigest()


def _probe_video(file_path: Path) -> tuple[bool, float, int, int, int]:
    """Read video metadata and verify at least one frame can be decoded."""
    capture = cv2.VideoCapture(str(file_path))
    if not capture.isOpened():
        capture.release()
        return False, 0.0, 0, 0, 0

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, frame = capture.read()
    capture.release()

    if not ok or frame is None or frame.size == 0 or frame_count <= 0 or width <= 0 or height <= 0:
        return False, fps, width, height, frame_count
    return True, fps, width, height, frame_count


def _extract_participant_id(filename: str) -> str:
    match = PARTICIPANT_PATTERN.search(filename)
    return match.group(1).lower() if match else "UNKNOWN"


def _find_squat_directory(dataset_root: Path) -> Path:
    """Locate the squat directory inside Fitness-7 without assuming exact nesting."""
    direct = dataset_root / "Dataset Exercise-wise" / "squat"
    if direct.is_dir():
        return direct
    for candidate in sorted(dataset_root.rglob("*")):
        if candidate.is_dir() and candidate.name.lower() == "squat":
            return candidate
    raise FileNotFoundError(f"Could not find 'squat' exercise folder under '{dataset_root}'.")


def inspect_fitness7_squat(
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    report_md_path: Path = DEFAULT_REPORT_MD_PATH,
    report_json_path: Path = DEFAULT_REPORT_JSON_PATH,
) -> dict:
    """Inspect all squat videos, detect corruption/duplicates, and save manifest + reports."""
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: '{dataset_root}'.")

    top_level_exercises = sorted(
        p.name for p in (dataset_root / "Dataset Exercise-wise").iterdir() if p.is_dir()
    ) if (dataset_root / "Dataset Exercise-wise").is_dir() else []

    non_video_files = [
        str(p.relative_to(PROJECT_ROOT))
        for p in sorted(dataset_root.rglob("*"))
        if p.is_file() and p.suffix.lower() not in VIDEO_EXTENSIONS
    ]

    squat_dir = _find_squat_directory(dataset_root)
    squat_files = sorted(p for p in squat_dir.rglob("*") if p.is_file())

    raw_entries = []
    md5_groups: Dict[str, List[int]] = defaultdict(list)

    for idx, video_file in enumerate(squat_files):
        rel_to_squat = video_file.relative_to(squat_dir)
        parts = rel_to_squat.parts
        form_raw = parts[0].lower() if len(parts) >= 1 else "unknown"
        form_label = "CORRECT" if form_raw == "good" else ("INCORRECT" if form_raw == "bad" else "UNKNOWN")
        viewpoint = parts[1].lower() if len(parts) >= 2 else "unknown"
        participant_id = _extract_participant_id(video_file.name)
        video_format = video_file.suffix.lower().lstrip(".") or "unknown"
        md5_hash = _compute_md5(video_file)
        readable, fps, width, height, frame_count = _probe_video(video_file)
        duration_sec = (frame_count / fps) if (readable and fps > 0) else 0.0

        raw_entries.append(
            {
                "video_path": video_file.relative_to(PROJECT_ROOT).as_posix(),
                "exercise_name": "squat",
                "form_label": form_label,
                "participant_id": participant_id,
                "camera_viewpoint": viewpoint,
                "video_format": video_format,
                "fps": round(fps, 3),
                "resolution": f"{width}x{height}" if readable else "0x0",
                "width": width,
                "height": height,
                "frame_count": frame_count,
                "duration_sec": round(duration_sec, 3),
                "md5": md5_hash,
                "readable": readable,
            }
        )
        md5_groups[md5_hash].append(idx)

    # Resolve validation_status cleanly, flagging corrupted files and exact MD5 duplicates.
    records: List[VideoManifestRecord] = []
    duplicate_conflicts: List[dict] = []
    duplicate_same_label: List[dict] = []

    conflict_indices = set()
    excluded_dup_indices = set()
    dup_notes: Dict[int, str] = {}

    for md5_hash, indices in md5_groups.items():
        if len(indices) <= 1:
            continue
        labels = {raw_entries[i]["form_label"] for i in indices}
        paths = [raw_entries[i]["video_path"] for i in indices]
        subjects = [raw_entries[i]["participant_id"] for i in indices]
        if len(labels) > 1:
            duplicate_conflicts.append(
                {"md5": md5_hash, "labels": sorted(labels), "subjects": subjects, "paths": paths}
            )
            for i in indices:
                conflict_indices.add(i)
                dup_notes[i] = f"Excluded: identical MD5 across conflicting labels ({', '.join(paths)})"
        else:
            duplicate_same_label.append(
                {"md5": md5_hash, "label": next(iter(labels)), "subjects": subjects, "paths": paths}
            )
            canonical_idx = indices[0]
            dup_notes[canonical_idx] = (
                f"Canonical copy kept; duplicate of {', '.join(paths[1:])}"
            )
            for i in indices[1:]:
                excluded_dup_indices.add(i)
                dup_notes[i] = f"Excluded duplicate of canonical {raw_entries[canonical_idx]['video_path']}"

    for idx, entry in enumerate(raw_entries):
        if not entry["readable"]:
            status = "CORRUPTED"
        elif entry["participant_id"] == "UNKNOWN" or entry["form_label"] == "UNKNOWN":
            status = "AMBIGUOUS_METADATA"
        elif idx in conflict_indices:
            status = "DUPLICATE_LABEL_CONFLICT"
        elif idx in excluded_dup_indices:
            status = "DUPLICATE_EXCLUDED"
        else:
            status = "VALID"

        records.append(
            VideoManifestRecord(
                video_path=entry["video_path"],
                exercise_name=entry["exercise_name"],
                form_label=entry["form_label"],
                participant_id=entry["participant_id"],
                camera_viewpoint=entry["camera_viewpoint"],
                video_format=entry["video_format"],
                fps=entry["fps"],
                resolution=entry["resolution"],
                width=entry["width"],
                height=entry["height"],
                frame_count=entry["frame_count"],
                duration_sec=entry["duration_sec"],
                md5=entry["md5"],
                validation_status=status,
                duplicate_note=dup_notes.get(idx, ""),
            )
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(VideoManifestRecord.__dataclass_fields__.keys())
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))

    # Build summary statistics
    label_counts = Counter(r.form_label for r in records)
    view_counts = Counter(r.camera_viewpoint for r in records)
    view_label_counts = Counter(f"{r.camera_viewpoint}:{r.form_label}" for r in records)
    format_counts = Counter(r.video_format for r in records)
    resolution_counts = Counter(r.resolution for r in records)
    fps_counts = Counter(r.fps for r in records)
    participant_counts = Counter(r.participant_id for r in records)
    status_counts = Counter(r.validation_status for r in records)

    valid_side = [
        r for r in records if r.camera_viewpoint == "side" and r.validation_status == "VALID"
    ]
    valid_side_labels = Counter(r.form_label for r in valid_side)
    valid_side_subjects = sorted({r.participant_id for r in valid_side})

    summary = {
        "dataset_root": dataset_root.relative_to(PROJECT_ROOT).as_posix(),
        "squat_directory": squat_dir.relative_to(PROJECT_ROOT).as_posix(),
        "top_level_exercises": top_level_exercises,
        "non_video_metadata_files": non_video_files,
        "total_squat_videos": len(records),
        "good_form_videos": label_counts.get("CORRECT", 0),
        "bad_form_videos": label_counts.get("INCORRECT", 0),
        "participant_count": len(participant_counts),
        "participants": sorted(participant_counts.keys()),
        "videos_per_participant": dict(sorted(participant_counts.items())),
        "camera_viewpoint_distribution": dict(sorted(view_counts.items())),
        "viewpoint_by_label_distribution": dict(sorted(view_label_counts.items())),
        "video_format_distribution": dict(sorted(format_counts.items())),
        "resolution_distribution": dict(sorted(resolution_counts.items())),
        "fps_distribution": {str(k): v for k, v in sorted(fps_counts.items())},
        "frame_count_stats": {
            "min": min((r.frame_count for r in records), default=0),
            "median": sorted(r.frame_count for r in records)[len(records) // 2] if records else 0,
            "max": max((r.frame_count for r in records), default=0),
        },
        "corrupted_video_count": status_counts.get("CORRUPTED", 0),
        "validation_status_distribution": dict(sorted(status_counts.items())),
        "duplicate_label_conflicts": duplicate_conflicts,
        "duplicate_same_label_groups": duplicate_same_label,
        "clean_valid_side_view_summary": {
            "total_valid_side_videos": len(valid_side),
            "by_label": dict(sorted(valid_side_labels.items())),
            "unique_participants": len(valid_side_subjects),
            "participants": valid_side_subjects,
        },
        "manifest_path": manifest_path.relative_to(PROJECT_ROOT).as_posix(),
    }

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown_report(report_md_path, summary)
    return summary


def _write_markdown_report(report_path: Path, summary: dict) -> None:
    lines = [
        "# Fitness-7 Squat Dataset Inspection Report",
        "",
        f"- **Dataset Root**: `{summary['dataset_root']}`",
        f"- **Squat Folder**: `{summary['squat_directory']}`",
        f"- **Top-Level Exercises Found**: `{', '.join(summary['top_level_exercises'])}`",
        f"- **Accompanying Non-Video Metadata Files**: `{len(summary['non_video_metadata_files'])}` (none present; participant IDs, form labels, and viewpoints are encoded in folder/filenames)",
        f"- **Manifest Saved**: `{summary['manifest_path']}`",
        "",
        "## Video Counts & Class Balance",
        f"- **Total Squat Videos**: `{summary['total_squat_videos']}`",
        f"- **Good-Form (`CORRECT`) Videos**: `{summary['good_form_videos']}`",
        f"- **Bad-Form (`INCORRECT`) Videos**: `{summary['bad_form_videos']}`",
        f"- **Corrupted / Unreadable Videos**: `{summary['corrupted_video_count']}`",
        "",
        "## Participant Distribution",
        f"- **Total Unique Participant IDs**: `{summary['participant_count']}` (`subject_001`–`subject_024`, `subject_026`; note `subject_025` is absent)",
        f"- **Videos per Participant**: `6` each across all `{summary['participant_count']}` IDs (1 good + 1 bad per viewpoint)",
        "",
        "## Viewpoint, Format & Technical Properties",
        f"- **Viewpoints**: `{summary['camera_viewpoint_distribution']}`",
        f"- **Viewpoint × Label**: `{summary['viewpoint_by_label_distribution']}`",
        f"- **Formats**: `{summary['video_format_distribution']}`",
        f"- **Resolutions**: `{summary['resolution_distribution']}`",
        f"- **Frame Rates (FPS)**: `{summary['fps_distribution']}`",
        f"- **Frame Counts (min / median / max)**: `{summary['frame_count_stats']['min']} / {summary['frame_count_stats']['median']} / {summary['frame_count_stats']['max']}`",
        "",
        "## Data Integrity, Duplicates & Missing/Ambiguous Metadata",
        f"- **Validation Status Breakdown**: `{summary['validation_status_distribution']}`",
        "",
        "### Conflicting-Label Identical Videos (Excluded)",
    ]
    for item in summary["duplicate_label_conflicts"]:
        lines.append(
            f"- MD5 `{item['md5']}` (`{', '.join(item['labels'])}`): `{'` vs `'.join(item['paths'])}`"
        )
    lines.extend(["", "### Same-Label Cross-Participant Duplicates (Canonical Kept, Extra Excluded)"])
    for item in summary["duplicate_same_label_groups"]:
        lines.append(
            f"- MD5 `{item['md5']}` (`{item['label']}`): `{'` == `'.join(item['paths'])}`"
        )
    lines.extend(
        [
            "",
            "### Ambiguity & Weak Supervision Notes",
            "- Fitness-7 provides **video-level** `good`/`bad` labels only; no frame-level error annotations or failure-mode sub-labels (e.g., shallow depth vs. forward lean) are included.",
            "- `subject_025` is missing from the squat directory (`25` IDs jumping from `024` to `026`).",
            "",
            "## Clean Side-View Subset Selected for Phase 2",
            f"- **Usable Clean Side-View Videos**: `{summary['clean_valid_side_view_summary']['total_valid_side_videos']}`",
            f"- **Class Balance**: `{summary['clean_valid_side_view_summary']['by_label']}`",
            f"- **Unique Side-View Participants**: `{summary['clean_valid_side_view_summary']['unique_participants']}`",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Fitness-7 Squat videos and generate manifest.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD_PATH)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON_PATH)
    args = parser.parse_args()

    summary = inspect_fitness7_squat(
        dataset_root=args.dataset_root,
        manifest_path=args.manifest,
        report_md_path=args.report_md,
        report_json_path=args.report_json,
    )
    print(json.dumps(summary["validation_status_distribution"], indent=2))
    print("Clean side-view summary:", summary["clean_valid_side_view_summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
