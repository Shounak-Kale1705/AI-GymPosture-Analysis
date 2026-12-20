"""Inspect Fitness-7 Push-Up videos and generate manifest + inspection report."""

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
from typing import Dict, List

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "Fitness7"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "PushUp" / "manifest.csv"
DEFAULT_REPORT_MD_PATH = PROJECT_ROOT / "reports" / "PushUp" / "dataset_inspection.md"
DEFAULT_REPORT_JSON_PATH = PROJECT_ROOT / "reports" / "PushUp" / "dataset_inspection_summary.json"

PARTICIPANT_PATTERN = re.compile(r"(subject_\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class PushUpManifestRecord:
    video_filename: str
    full_video_path: str
    participant_id: str
    exercise: str
    form_label: str
    camera_viewpoint: str
    video_format: str
    frame_rate: float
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
            digest.update(chunk)
    return digest.hexdigest()


def _probe_video(file_path: Path) -> tuple[bool, float, int, int, int]:
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        cap.release()
        return False, 0.0, 0, 0, 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None or frame.size == 0 or fc <= 0 or w <= 0 or h <= 0:
        return False, fps, w, h, fc
    return True, fps, w, h, fc


def inspect_push_up_dataset(
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    report_md_path: Path = DEFAULT_REPORT_MD_PATH,
    report_json_path: Path = DEFAULT_REPORT_JSON_PATH,
) -> dict:
    pu_dir = dataset_root / "Dataset Exercise-wise" / "push_up"
    if not pu_dir.is_dir():
        raise FileNotFoundError(f"Push-up directory not found: '{pu_dir}'.")

    video_files = sorted(p for p in pu_dir.rglob("*") if p.is_file())
    raw_entries = []
    md5_groups: Dict[str, List[int]] = defaultdict(list)

    for idx, video_file in enumerate(video_files):
        parts = video_file.relative_to(pu_dir).parts
        form_raw = parts[0].lower() if len(parts) >= 1 else "unknown"
        form_label = "CORRECT" if form_raw == "good" else ("INCORRECT" if form_raw == "bad" else "UNKNOWN")
        viewpoint = parts[1].lower() if len(parts) >= 2 else "unknown"
        match = PARTICIPANT_PATTERN.search(video_file.name)
        participant_id = match.group(1).lower() if match else "UNKNOWN"
        video_format = video_file.suffix.lower().lstrip(".") or "unknown"
        md5_hash = _compute_md5(video_file)
        readable, fps, w, h, fc = _probe_video(video_file)
        dur = (fc / fps) if (readable and fps > 0) else 0.0

        raw_entries.append(
            {
                "video_filename": video_file.name,
                "full_video_path": video_file.relative_to(PROJECT_ROOT).as_posix(),
                "participant_id": participant_id,
                "exercise": "push_up",
                "form_label": form_label,
                "camera_viewpoint": viewpoint,
                "video_format": video_format,
                "frame_rate": round(fps, 3),
                "resolution": f"{w}x{h}" if readable else "0x0",
                "width": w,
                "height": h,
                "frame_count": fc,
                "duration_sec": round(dur, 3),
                "md5": md5_hash,
                "readable": readable,
            }
        )
        md5_groups[md5_hash].append(idx)

    duplicate_conflicts, duplicate_same_label = [], []
    conflict_indices, excluded_dup_indices = set(), set()
    dup_notes: Dict[int, str] = {}

    for md5_hash, indices in md5_groups.items():
        if len(indices) <= 1:
            continue
        labels = {raw_entries[i]["form_label"] for i in indices}
        paths = [raw_entries[i]["full_video_path"] for i in indices]
        subjects = [raw_entries[i]["participant_id"] for i in indices]
        if len(labels) > 1:
            duplicate_conflicts.append({"md5": md5_hash, "labels": sorted(labels), "subjects": subjects, "paths": paths})
            for i in indices:
                conflict_indices.add(i)
                dup_notes[i] = f"Excluded conflicting MD5 ({', '.join(paths)})"
        else:
            duplicate_same_label.append({"md5": md5_hash, "label": next(iter(labels)), "subjects": subjects, "paths": paths})
            dup_notes[indices[0]] = f"Canonical kept; duplicate of {', '.join(paths[1:])}"
            for i in indices[1:]:
                excluded_dup_indices.add(i)
                dup_notes[i] = f"Excluded duplicate of {raw_entries[indices[0]]['full_video_path']}"

    records: List[PushUpManifestRecord] = []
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
            PushUpManifestRecord(
                video_filename=entry["video_filename"],
                full_video_path=entry["full_video_path"],
                participant_id=entry["participant_id"],
                exercise=entry["exercise"],
                form_label=entry["form_label"],
                camera_viewpoint=entry["camera_viewpoint"],
                video_format=entry["video_format"],
                frame_rate=entry["frame_rate"],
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
    fieldnames = list(PushUpManifestRecord.__dataclass_fields__.keys())
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))

    valid_side = [r for r in records if r.camera_viewpoint == "side" and r.validation_status == "VALID"]
    summary = {
        "total_videos": len(records),
        "good_form_videos": sum(1 for r in records if r.form_label == "CORRECT"),
        "bad_form_videos": sum(1 for r in records if r.form_label == "INCORRECT"),
        "participant_count": len({r.participant_id for r in records}),
        "camera_viewpoint_distribution": dict(sorted(Counter(r.camera_viewpoint for r in records).items())),
        "resolution_distribution": dict(sorted(Counter(r.resolution for r in records).items())),
        "fps_distribution": {str(k): v for k, v in sorted(Counter(r.frame_rate for r in records).items())},
        "frame_count_stats": {
            "min": min(r.frame_count for r in records),
            "median": sorted(r.frame_count for r in records)[len(records) // 2],
            "max": max(r.frame_count for r in records),
        },
        "corrupted_video_count": sum(1 for r in records if r.validation_status == "CORRUPTED"),
        "validation_status_distribution": dict(sorted(Counter(r.validation_status for r in records).items())),
        "duplicate_label_conflicts": duplicate_conflicts,
        "duplicate_same_label_groups": duplicate_same_label,
        "selected_viewpoint": "side",
        "selected_viewpoint_valid_summary": {
            "total_valid_videos": len(valid_side),
            "by_label": dict(sorted(Counter(r.form_label for r in valid_side).items())),
            "unique_participants": len({r.participant_id for r in valid_side}),
        },
    }

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Fitness-7 Push-Up Dataset Inspection Report",
        "",
        f"- **Total Videos**: `{summary['total_videos']}` (`{summary['good_form_videos']}` `CORRECT`, `{summary['bad_form_videos']}` `INCORRECT`)",
        f"- **Participants**: `{summary['participant_count']}` (`subject_001`–`subject_024`)",
        f"- **Viewpoints**: `{summary['camera_viewpoint_distribution']}`",
        f"- **FPS**: `{summary['fps_distribution']}` | **Frames (min/med/max)**: `{summary['frame_count_stats']['min']} / {summary['frame_count_stats']['median']} / {summary['frame_count_stats']['max']}`",
        f"- **Corrupted**: `{summary['corrupted_video_count']}` | **Validation Breakdown**: `{summary['validation_status_distribution']}`",
        f"- **Selected Viewpoint**: `side` (`{summary['selected_viewpoint_valid_summary']['total_valid_videos']}` clean videos, `{summary['selected_viewpoint_valid_summary']['by_label']}`, `{summary['selected_viewpoint_valid_summary']['unique_participants']}` unique participants)",
    ]
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    s = inspect_push_up_dataset()
    print("Validation breakdown:", s["validation_status_distribution"])
    print("Clean side-view:", s["selected_viewpoint_valid_summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
