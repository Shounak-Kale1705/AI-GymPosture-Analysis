"""Phase 7 & Phase 8: Generate Bicep Curl evaluation reports, CSV exports, and charts."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from posture_analysis import BicepCurlPostureAnalyzer, PostureAssessment, PostureStatus
from repetition_counter import BicepCurlRepetitionCounter


REPORTS_DIR = PROJECT_ROOT / "reports" / "BicepCurl"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "BicepCurl"
SUMMARY_JSON = REPORTS_DIR / "training_summary.json"
SPLITS_JSON = PROCESSED_DIR / "splits.json"
ANNOTATIONS_CSV = PROCESSED_DIR / "rep_annotations.csv"
FEATURES_DIR = PROCESSED_DIR / "features"


def _save_confusion_matrix_plot(summary: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    combos = [
        ("Random Forest - Val", summary["random_forest"]["val"]["confusion_matrix"]),
        ("Random Forest - Test", summary["random_forest"]["test"]["confusion_matrix"]),
        ("PyTorch GRU - Val", summary["gru"]["val"]["confusion_matrix"]),
        ("PyTorch GRU - Test", summary["gru"]["test"]["confusion_matrix"]),
    ]
    labels = ["INCORRECT", "CORRECT"]
    for ax, (title, cm) in zip(axes.flat, combos):
        arr = np.array(cm, dtype=np.int64)
        im = ax.imshow(arr, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1], labels=labels)
        ax.set_yticks([0, 1], labels=labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        thresh = arr.max() / 2.0 if arr.size else 0.5
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(arr[i, j]),
                    ha="center",
                    va="center",
                    color="white" if arr[i, j] > thresh else "black",
                    fontsize=12,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_loss_curve_plot(summary: dict, out_path: Path) -> None:
    history = summary["gru"]["history"]
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    best_ep = summary["gru"]["best_epoch"]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(epochs, tr_loss, label="Train Loss", linewidth=2)
    ax.plot(epochs, va_loss, label="Validation Loss", linewidth=2)
    ax.axvline(best_ep, color="green", linestyle="--", label=f"Best Epoch ({best_ep})")
    ax.set_title("Bicep Curl GRU: Training vs. Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_class_distribution_plot(splits: dict, out_path: Path) -> None:
    split_names = ["train", "val", "test"]
    correct_counts = [splits[s]["class_distribution"].get("CORRECT", 0) for s in split_names]
    incorrect_counts = [splits[s]["class_distribution"].get("INCORRECT", 0) for s in split_names]

    x = np.arange(len(split_names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - w / 2, correct_counts, width=w, label="CORRECT", color="#3cb371")
    ax.bar(x + w / 2, incorrect_counts, width=w, label="INCORRECT", color="#e05252")
    ax.set_xticks(x, [s.upper() for s in split_names])
    ax.set_ylabel("Video Count")
    ax.set_title("Bicep Curl (Front-View): Participant-Wise Split Class Distribution")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for idx, val in enumerate(correct_counts):
        ax.text(idx - w / 2, val + 0.3, str(val), ha="center")
    for idx, val in enumerate(incorrect_counts):
        ax.text(idx + w / 2, val + 0.3, str(val), ha="center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_model_comparison_plot(summary: dict, out_path: Path) -> None:
    metrics = ["accuracy", "balanced_accuracy", "f1_macro"]
    labels = ["Accuracy", "Balanced Acc", "Macro F1", "INCORRECT Recall"]
    rf_val = [summary["random_forest"]["val"][m] for m in metrics] + [
        summary["random_forest"]["val"]["per_class"]["INCORRECT"]["recall"]
    ]
    gru_val = [summary["gru"]["val"][m] for m in metrics] + [
        summary["gru"]["val"]["per_class"]["INCORRECT"]["recall"]
    ]
    rf_test = [summary["random_forest"]["test"][m] for m in metrics] + [
        summary["random_forest"]["test"]["per_class"]["INCORRECT"]["recall"]
    ]
    gru_test = [summary["gru"]["test"][m] for m in metrics] + [
        summary["gru"]["test"]["per_class"]["INCORRECT"]["recall"]
    ]

    x = np.arange(len(labels))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - 1.5 * w, rf_val, width=w, label="RF (Val)", color="#4c72b0")
    ax.bar(x - 0.5 * w, gru_val, width=w, label="GRU (Val)", color="#55a868")
    ax.bar(x + 0.5 * w, rf_test, width=w, label="RF (Test)", color="#8172b3")
    ax.bar(x + 1.5 * w, gru_test, width=w, label="GRU (Test)", color="#dd8452")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Random Forest vs. PyTorch GRU on Held-Out Participants")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _run_counter_on_cached_video(cache_path: Path) -> dict:
    """Run BicepCurlRepetitionCounter on cached per-frame arm angles of one video."""
    data = np.load(cache_path, allow_pickle=False)
    l_elb = data["left_elbow_angle"]
    r_elb = data["right_elbow_angle"]
    l_up = data["left_upper_arm_angle"]
    r_up = data["right_upper_arm_angle"]
    l_ok = data["left_arm_valid"]
    r_ok = data["right_arm_valid"]
    torso = data["torso_inclination"]
    ts_arr = data["timestamps_ms"]

    # Smooth angles with a 3-frame rolling window matching live analyzer smoothing
    counter = BicepCurlRepetitionCounter()
    from collections import deque
    l_hist, r_hist, lu_hist, ru_hist, t_hist = (
        deque(maxlen=3), deque(maxlen=3), deque(maxlen=3), deque(maxlen=3), deque(maxlen=3)
    )
    err_streak = 0

    for i in range(len(ts_arr)):
        lv = bool(l_ok[i]) and math.isfinite(float(l_elb[i])) and math.isfinite(float(l_up[i]))
        rv = bool(r_ok[i]) and math.isfinite(float(r_elb[i])) and math.isfinite(float(r_up[i]))
        tv = math.isfinite(float(torso[i]))
        if not (lv or rv) or not tv:
            a = PostureAssessment(
                posture_correct=False,
                posture_status=PostureStatus.UNCERTAIN,
                landmarks_reliable=False,
            )
            counter.update_assessment(a, timestamp_ms=int(ts_arr[i]))
            continue

        if lv:
            l_hist.append(float(l_elb[i]))
            lu_hist.append(float(l_up[i]))
        if rv:
            r_hist.append(float(r_elb[i]))
            ru_hist.append(float(r_up[i]))
        t_hist.append(float(torso[i]))

        s_t = sum(t_hist) / len(t_hist)
        s_le = (sum(l_hist) / len(l_hist)) if (lv and l_hist) else None
        s_re = (sum(r_hist) / len(r_hist)) if (rv and r_hist) else None
        s_lu = (sum(lu_hist) / len(lu_hist)) if (lv and lu_hist) else None
        s_ru = (sum(ru_hist) / len(ru_hist)) if (rv and ru_hist) else None

        max_u = max([v for v in (s_lu, s_ru) if v is not None], default=0.0)
        raw_err = (s_t > 15.0) or (max_u > 55.0)
        err_streak = (err_streak + 1) if raw_err else 0
        is_bad = err_streak >= 3

        a = PostureAssessment(
            posture_correct=(not is_bad),
            posture_status=PostureStatus.INCORRECT if is_bad else PostureStatus.CORRECT,
            torso_angle=s_t,
            detected_form_issue=("Torso/upper-arm swing" if is_bad else None),
            active_side="LEFT" if (s_le is not None and (s_re is None or s_le <= s_re)) else "RIGHT",
            landmarks_reliable=True,
            left_elbow_angle=s_le,
            right_elbow_angle=s_re,
            left_upper_arm_angle=s_lu,
            right_upper_arm_angle=s_ru,
            left_arm_valid=lv,
            right_arm_valid=rv,
        )
        counter.update_assessment(a, timestamp_ms=int(ts_arr[i]))

    return {
        "left_valid_reps": counter.left_reps,
        "right_valid_reps": counter.right_reps,
        "total_valid_reps": counter.successful_reps,
        "total_detected_cycles": counter.total_detected_cycles,
        "invalid_attempts": counter.invalid_attempts,
        "events": counter.detected_events,
    }


def _evaluate_synthetic_rep_benchmark() -> dict:
    """Evaluate BicepCurlRepetitionCounter on deterministic synthetic scenarios with exact GT."""
    counter = BicepCurlRepetitionCounter()

    def step(l_elb, r_elb, status=PostureStatus.CORRECT, issue=None, ts=0):
        a = PostureAssessment(
            posture_correct=(status == PostureStatus.CORRECT),
            posture_status=status,
            torso_angle=5.0 if status == PostureStatus.CORRECT else 25.0,
            detected_form_issue=issue,
            active_side="LEFT" if (l_elb is not None and (r_elb is None or l_elb <= r_elb)) else "RIGHT",
            landmarks_reliable=(status != PostureStatus.UNCERTAIN),
            left_elbow_angle=l_elb,
            right_elbow_angle=r_elb,
            left_upper_arm_angle=15.0,
            right_upper_arm_angle=15.0,
            left_arm_valid=(l_elb is not None and status != PostureStatus.UNCERTAIN),
            right_arm_valid=(r_elb is not None and status != PostureStatus.UNCERTAIN),
        )
        return counter.update_assessment(a, timestamp_ms=ts)

    scenarios = []
    # Scenario 1: 2 left + 2 right valid alternating curls (GT = 4 valid, 4 raw)
    counter.reset()
    ts = 0
    for arm in ("LEFT", "RIGHT", "LEFT", "RIGHT"):
        for ang in (165, 130, 80, 40, 85, 130, 165):
            ts += 150
            step(ang if arm == "LEFT" else 165, ang if arm == "RIGHT" else 165, ts=ts)
    scenarios.append(("Alternating 2L+2R Valid", 4, 4, counter.successful_reps, counter.total_detected_cycles, counter.left_reps, counter.right_reps))

    # Scenario 2: 1 valid L, 1 bad-form R, 1 incomplete L, 1 valid R (GT = 2 valid, 3 raw cycles)
    counter.reset()
    ts = 0
    for ang in (165, 130, 40, 130, 165):
        ts += 150; step(ang, 165, ts=ts)
    for ang, st in ((165, PostureStatus.CORRECT), (125, PostureStatus.INCORRECT), (40, PostureStatus.INCORRECT), (125, PostureStatus.CORRECT), (165, PostureStatus.CORRECT)):
        ts += 150; step(165, ang, status=st, issue=("Excessive shoulder swinging" if st == PostureStatus.INCORRECT else None), ts=ts)
    for ang in (165, 130, 95, 130, 165):  # shallow incomplete curl (never <= 65)
        ts += 150; step(ang, 165, ts=ts)
    for ang in (165, 130, 40, 130, 165):
        ts += 150; step(165, ang, ts=ts)
    scenarios.append(("Mixed Valid/Bad/Incomplete", 2, 3, counter.successful_reps, counter.total_detected_cycles, counter.left_reps, counter.right_reps))

    # Scenario 3: Temporary tracking loss mid-curl -> recovers and counts (GT = 1 valid, 1 raw)
    counter.reset()
    ts = 0
    for l_ang, st in ((165, PostureStatus.CORRECT), (130, PostureStatus.CORRECT), (45, PostureStatus.CORRECT), (None, PostureStatus.UNCERTAIN), (None, PostureStatus.UNCERTAIN), (125, PostureStatus.CORRECT), (165, PostureStatus.CORRECT)):
        ts += 150; step(l_ang, 165 if st != PostureStatus.UNCERTAIN else None, status=st, ts=ts)
    scenarios.append(("Brief Tracking Loss Recovery", 1, 1, counter.successful_reps, counter.total_detected_cycles, counter.left_reps, counter.right_reps))

    errs = [abs(s[3] - s[1]) for s in scenarios]
    mae = float(np.mean(errs))
    rmse = float(math.sqrt(np.mean([e * e for e in errs])))
    exact_acc = float(np.mean([1.0 if s[3] == s[1] else 0.0 for s in scenarios]))
    within_one = float(np.mean([1.0 if abs(s[3] - s[1]) <= 1 else 0.0 for s in scenarios]))
    return {
        "scenarios": [
            {
                "name": s[0],
                "gt_valid": s[1],
                "gt_raw_cycles": s[2],
                "pred_valid": s[3],
                "pred_raw_cycles": s[4],
                "pred_left": s[5],
                "pred_right": s[6],
            }
            for s in scenarios
        ],
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "exact_accuracy": round(exact_acc, 4),
        "within_one_accuracy": round(within_one, 4),
    }


def _evaluate_verified_rep_annotations(splits_meta: dict, tolerance_ms: int = 750) -> Optional[dict]:
    """Evaluate rep counter against HUMAN_VERIFIED rows in rep_annotations.csv if available."""
    if not ANNOTATIONS_CSV.is_file():
        return None

    with ANNOTATIONS_CSV.open("r", newline="", encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))

    verified = [r for r in all_rows if r.get("verification_status") == "HUMAN_VERIFIED"]
    if not verified:
        return None

    by_video: Dict[str, List[dict]] = {}
    for r in verified:
        by_video.setdefault(r["video_id"], []).append(r)

    video_rows = []
    tp, fp, fn, dup_count = 0, 0, 0, 0
    count_errors = []

    for vid_id, gt_list in sorted(by_video.items()):
        cache_path = FEATURES_DIR / f"{vid_id}.npz"
        if not cache_path.is_file():
            continue
        pred = _run_counter_on_cached_video(cache_path)
        pred_events = pred["events"]

        gt_valid = sum(1 for g in gt_list if g["form_label"] == "CORRECT")
        gt_total = len(gt_list)
        count_errors.append(abs(pred["total_valid_reps"] - gt_valid))

        matched_gt = set()
        for pe in pred_events:
            p_mid = 0.5 * (pe["start_ms"] + pe["end_ms"])
            best_idx = None
            best_dist = tolerance_ms + 1
            for gi, ge in enumerate(gt_list):
                if ge["active_arm"] != pe["arm"]:
                    continue
                g_mid = 0.5 * (int(ge["rep_start_timestamp_ms"]) + int(ge["rep_end_timestamp_ms"]))
                dist = abs(p_mid - g_mid)
                if dist <= tolerance_ms and dist < best_dist:
                    best_dist = dist
                    best_idx = gi
            if best_idx is not None:
                if best_idx in matched_gt:
                    dup_count += 1
                    fp += 1
                else:
                    matched_gt.add(best_idx)
                    tp += 1
            else:
                fp += 1

        fn += gt_total - len(matched_gt)
        video_rows.append(
            {
                "video_id": vid_id,
                "gt_total": gt_total,
                "gt_valid": gt_valid,
                "pred_raw_cycles": pred["total_detected_cycles"],
                "pred_valid": pred["total_valid_reps"],
                "pred_left": pred["left_valid_reps"],
                "pred_right": pred["right_valid_reps"],
            }
        )

    if not video_rows:
        return None

    mae = float(np.mean(count_errors))
    rmse = float(math.sqrt(np.mean([e * e for e in count_errors])))
    exact_acc = float(np.mean([1.0 if e == 0 else 0.0 for e in count_errors]))
    within_one = float(np.mean([1.0 if e <= 1 else 0.0 for e in count_errors]))
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "verified_videos": len(video_rows),
        "verified_reps": len(verified),
        "tolerance_ms": tolerance_ms,
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "exact_accuracy": round(exact_acc, 4),
        "within_one_accuracy": round(within_one, 4),
        "event_precision": round(prec, 4),
        "event_recall": round(rec, 4),
        "event_f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "duplicates": dup_count,
        "video_rows": video_rows,
    }


def generate_all_bicep_curl_reports() -> dict:
    """Generate Reports 2-5, CSV exports, and evaluation charts under reports/BicepCurl/."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    splits_meta = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))

    _save_confusion_matrix_plot(summary, REPORTS_DIR / "confusion_matrix.png")
    _save_loss_curve_plot(summary, REPORTS_DIR / "gru_loss_curve.png")
    _save_class_distribution_plot(splits_meta["splits"], REPORTS_DIR / "class_distribution.png")
    _save_model_comparison_plot(summary, REPORTS_DIR / "model_comparison.png")

    # Export posture_metrics.csv
    posture_csv_rows = []
    for model_name, key in (("RandomForest", "random_forest"), ("PyTorchGRU", "gru")):
        for sp_name in ("train", "val", "test"):
            m = summary[key][sp_name]
            posture_csv_rows.append(
                {
                    "model": model_name,
                    "split": sp_name,
                    "accuracy": m["accuracy"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "precision_macro": m["precision_macro"],
                    "recall_macro": m["recall_macro"],
                    "f1_macro": m["f1_macro"],
                    "f1_weighted": m["f1_weighted"],
                    "incorrect_precision": m["per_class"]["INCORRECT"]["precision"],
                    "incorrect_recall": m["per_class"]["INCORRECT"]["recall"],
                    "correct_precision": m["per_class"]["CORRECT"]["precision"],
                    "correct_recall": m["per_class"]["CORRECT"]["recall"],
                }
            )
    with (REPORTS_DIR / "posture_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(posture_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(posture_csv_rows)

    # Repetition counter evaluation (check HUMAN_VERIFIED first; never fabricate GT)
    verified_eval = _evaluate_verified_rep_annotations(splits_meta)
    synthetic_eval = _evaluate_synthetic_rep_benchmark()

    heldout_records = [
        r for r in splits_meta["video_records"] if r["split"] in ("val", "test")
    ]
    unverified_video_outputs = []
    for rec in heldout_records:
        cache_path = FEATURES_DIR / f"{rec['video_id']}.npz"
        if not cache_path.is_file():
            continue
        out = _run_counter_on_cached_video(cache_path)
        unverified_video_outputs.append(
            {
                "video_id": rec["video_id"],
                "participant_id": rec["participant_id"],
                "split": rec["split"],
                "parent_video_label": rec["form_label"],
                "pred_raw_cycles": out["total_detected_cycles"],
                "pred_valid_reps": out["total_valid_reps"],
                "pred_left_valid": out["left_valid_reps"],
                "pred_right_valid": out["right_valid_reps"],
                "pred_invalid_attempts": out["invalid_attempts"],
            }
        )

    with (REPORTS_DIR / "repetition_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(unverified_video_outputs[0].keys()))
        writer.writeheader()
        writer.writerows(unverified_video_outputs)

    _write_training_report(REPORTS_DIR / "training_report.md", summary, splits_meta)
    _write_posture_report(REPORTS_DIR / "posture_evaluation.md", summary)
    _write_repetition_report(
        REPORTS_DIR / "repetition_evaluation.md",
        verified_eval,
        synthetic_eval,
        unverified_video_outputs,
    )
    _write_final_report(
        REPORTS_DIR / "final_model_report.md",
        summary,
        verified_eval,
        synthetic_eval,
    )
    return {
        "verified_rep_eval": verified_eval,
        "synthetic_rep_eval": synthetic_eval,
        "heldout_videos_processed": len(unverified_video_outputs),
    }


def _write_training_report(path: Path, summary: dict, splits_meta: dict) -> None:
    rf = summary["random_forest"]
    gru = summary["gru"]
    sp = summary["splits"]
    lines = [
        "# Bicep Curl Model Training Report",
        "",
        "## Preprocessing & Feature Extraction",
        "- **Pose Model**: `models/pose_landmarker_lite.task` (`RunningMode.VIDEO`, initialized once).",
        "- **Selected Camera Viewpoint**: `front` (`48` deduplicated videos across `24` participants; `sample_stride=2` at `7.5 FPS`).",
        "- **Required Landmarks**: `LEFT_SHOULDER`, `RIGHT_SHOULDER`, `LEFT_ELBOW`, `RIGHT_ELBOW`, `LEFT_WRIST`, `RIGHT_WRIST`, `LEFT_HIP`, `RIGHT_HIP`.",
        "- **Coordinate Normalization**: Pixel-aspect-ratio corrected `(x*W, y*H)`, mid-hip centered, scaled by `max(shoulder_width, torso_height)`.",
        "- **Extracted Features**: `18` chronological per-frame features (elbow angles, upper-arm angles, normalized elbow displacement, shoulder elevation/tilt, torso inclination/lateral lean/z-lean, visibility) resampled to `64` steps for GRU; `93` video-level statistical & angular-velocity features for Random Forest.",
        "",
        "## Participant-Wise Dataset Splitting",
        f"- **Train**: `{sp['train']['participant_count']}` participants (`{', '.join(sp['train']['participants'])}`), `{sp['train']['video_count']}` videos (`{sp['train']['class_distribution']}`)",
        f"- **Validation**: `{sp['val']['participant_count']}` participants (`{', '.join(sp['val']['participants'])}`), `{sp['val']['video_count']}` videos (`{sp['val']['class_distribution']}`)",
        f"- **Test**: `{sp['test']['participant_count']}` participants (`{', '.join(sp['test']['participants'])}`), `{sp['test']['video_count']}` videos (`{sp['test']['class_distribution']}`)",
        "- **Normalization Fit Scope**: `StandardScaler` (RF) and `(seq_mean, seq_std)` (GRU) fitted strictly on `train`.",
        "",
        "## Random Forest Configuration & Results",
        f"- **Training Duration**: `{rf['training_duration_sec']}s` (`{rf['num_trials']}` inner 4-fold `StratifiedGroupKFold` trials)",
        f"- **Best Parameters**: `{rf['best_params']}`",
        f"- **Inner CV Macro F1**: `{rf['cv_macro_f1']}` | **Validation Accuracy / Macro F1**: `{rf['val']['accuracy']}` / `{rf['val']['f1_macro']}`",
        "",
        "## PyTorch GRU Configuration & Results",
        f"- **Architecture**: `BicepCurlGRUClassifier` (`input_size=18`, `hidden_size=32`, `num_layers=2`, `dropout=0.3`, LayerNorm + last/mean pooling)",
        f"- **Training Setup**: Adam (`lr=0.001`, `weight_decay=1e-3`), class-weighted `CrossEntropyLoss`, gradient clip `1.0`, early stopping (`patience=25`)",
        f"- **Training Duration**: `{gru['training_duration_sec']}s` on `{gru['device_used']}` | **Best Epoch**: `{gru['best_epoch']} / {gru['epochs_ran']}`",
        f"- **Validation Accuracy / Macro F1**: `{gru['val']['accuracy']}` / `{gru['val']['f1_macro']}`",
        f"- **Loss Curve**: `reports/BicepCurl/gru_loss_curve.png`",
        "",
        "## Model Selection",
        f"- **Selected Model**: `{summary['selected_model_type']}` (`{summary['selected_model_path']}`)",
        f"- **Reason**: {summary['selection_reason']}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_posture_report(path: Path, summary: dict) -> None:
    lines = [
        "# Bicep Curl Posture Classification Evaluation Report",
        "",
        f"- **Selected Model**: `{summary['selected_model_type']}` (`{summary['selected_model_path']}`)",
        "- **CSV Export**: `reports/BicepCurl/posture_metrics.csv`",
        "- **Charts**: `confusion_matrix.png`, `gru_loss_curve.png`, `class_distribution.png`, `model_comparison.png`",
        "",
        "## Held-Out Participant Evaluation Comparison",
        "",
        "| Model | Split | Accuracy | Balanced Acc | Macro Prec | Macro Rec | Macro F1 | INCORRECT Recall | CORRECT Recall | Confusion Matrix `[INC, COR]` |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for label, key in (("Random Forest", "random_forest"), ("PyTorch GRU", "gru")):
        for sp in ("val", "test"):
            m = summary[key][sp]
            lines.append(
                f"| {label} | `{sp}` | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
                f"{m['precision_macro']:.4f} | {m['recall_macro']:.4f} | {m['f1_macro']:.4f} | "
                f"{m['per_class']['INCORRECT']['recall']:.4f} | {m['per_class']['CORRECT']['recall']:.4f} | "
                f"`{m['confusion_matrix']}` |"
            )

    lines.extend(
        [
            "",
            "## Known Limitations & Honest Assessment",
            "- **Small Held-Out Sample Size**: Validation (`n=8` videos, `4` participants) and Test (`n=8` videos, `4` participants) are small; single-video flips change accuracy by `12.5%`.",
            "- **Generalization Gap on Test Split**: While GRU reached `0.8750` on validation (and RF `0.7500`), both scored `0.3750` on the `4`-subject test split, showing overfitting (`train=1.000`) on only `32` video-level training samples.",
            "- **Video-Level Weak Labels**: Fitness-7 does not provide per-repetition or per-frame ground truth.",
            "- **Front-View Depth Compression**: Forward/backward sagittal torso lean relies on MediaPipe `z` depth and vertical torso shifts rather than a true side profile.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_repetition_report(
    path: Path,
    verified_eval: Optional[dict],
    synthetic_eval: dict,
    unverified_video_outputs: List[dict],
) -> None:
    lines = ["# Bicep Curl Repetition-Counting Evaluation Report", ""]
    if verified_eval is not None:
        lines.extend(
            [
                f"- **Verified Ground Truth**: `{verified_eval['verified_reps']}` human-verified reps across `{verified_eval['verified_videos']}` videos (matching tolerance `±{verified_eval['tolerance_ms']} ms`).",
                f"- **MAE**: `{verified_eval['mae']}` | **RMSE**: `{verified_eval['rmse']}` | **Exact Accuracy**: `{verified_eval['exact_accuracy']}` | **Within-1 Accuracy**: `{verified_eval['within_one_accuracy']}`",
                f"- **Event Detection Precision / Recall / F1**: `{verified_eval['event_precision']}` / `{verified_eval['event_recall']}` / `{verified_eval['event_f1']}`",
                f"- **Missed (`FN`) / False Positives (`FP`) / Duplicates**: `{verified_eval['fn']}` / `{verified_eval['fp']}` / `{verified_eval['duplicates']}`",
                "",
                "| Video ID | GT Total | GT Valid | Pred Raw Cycles | Pred Valid | Left Valid | Right Valid |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in verified_eval["video_rows"]:
            lines.append(
                f"| `{r['video_id']}` | {r['gt_total']} | {r['gt_valid']} | {r['pred_raw_cycles']} | {r['pred_valid']} | {r['pred_left']} | {r['pred_right']} |"
            )
    else:
        lines.extend(
            [
                "## Independent Ground-Truth Validation Status",
                "> **IMPORTANT**: `0` rows in `data/processed/BicepCurl/rep_annotations.csv` are currently marked `HUMAN_VERIFIED` (all `641` entries are `AUTO_PROPOSED` candidate intervals). Therefore, **repetition-counting MAE, RMSE, precision, and recall on Fitness-7 videos have NOT yet been independently validated against human ground truth.**",
                "",
                "To establish human-verified ground truth and re-run this evaluation:",
                "```powershell",
                ".\\.venv\\Scripts\\python.exe training/annotate_bicep_curl_reps.py --review",
                ".\\.venv\\Scripts\\python.exe training/evaluate_bicep_curl.py",
                "```",
                "",
                "## Controlled Synthetic Benchmark (Known Ground-Truth Sequences)",
                f"- **MAE**: `{synthetic_eval['mae']}` | **RMSE**: `{synthetic_eval['rmse']}` | **Exact Count Accuracy**: `{synthetic_eval['exact_accuracy']}` | **Within-1 Accuracy**: `{synthetic_eval['within_one_accuracy']}`",
                "",
                "| Scenario | GT Valid | GT Raw | Pred Valid | Pred Raw | Pred Left | Pred Right |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in synthetic_eval["scenarios"]:
            lines.append(
                f"| {s['name']} | {s['gt_valid']} | {s['gt_raw_cycles']} | {s['pred_valid']} | {s['pred_raw_cycles']} | {s['pred_left']} | {s['pred_right']} |"
            )

    lines.extend(
        [
            "",
            "## Held-Out Fitness-7 Videos: Raw Cycle Detection vs. Form-Gated Valid Counts (Unverified)",
            "*Note: These are raw vs. form-filtered counts produced by `BicepCurlRepetitionCounter` on cached landmarks; they are not ground-truth accuracy figures.*",
            "",
            "| Video ID | Split | Parent Label | Raw Cycles | Valid Reps | Left Valid | Right Valid | Invalid Attempts |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in unverified_video_outputs:
        lines.append(
            f"| `{r['video_id']}` | `{r['split']}` | `{r['parent_video_label']}` | {r['pred_raw_cycles']} | {r['pred_valid_reps']} | {r['pred_left_valid']} | {r['pred_right_valid']} | {r['pred_invalid_attempts']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_final_report(
    path: Path,
    summary: dict,
    verified_eval: Optional[dict],
    synthetic_eval: dict,
) -> None:
    rep_status_line = (
        f"Verified MAE={verified_eval['mae']}, Event F1={verified_eval['event_f1']}"
        if verified_eval is not None
        else (
            f"Synthetic benchmark MAE={synthetic_eval['mae']} (Exact={synthetic_eval['exact_accuracy']}); "
            "Fitness-7 video rep-counting accuracy NOT YET independently validated pending human review of `rep_annotations.csv`"
        )
    )
    lines = [
        "# Bicep Curl Combined Final Model Report",
        "",
        "## 1. Project Summary",
        "Extended the AI Gym Posture system with Fitness-7 Bicep Curl posture classification and independent dual-arm repetition counting while preserving existing Squat models and functionality.",
        "",
        "## 2. Dataset Summary",
        "- `150` Fitness-7 `bicep_curl` videos inspected; `10` conflicting-label duplicates and `2` same-label duplicates excluded.",
        "- Selected `front` viewpoint (`48` clean videos: `24` `CORRECT`, `24` `INCORRECT` across `24` participants; `16` train / `4` val / `4` test).",
        "",
        "## 3. Posture Classifier & Model Selection",
        f"- **Selected Model**: `{summary['selected_model_type']}` (`{summary['selected_model_path']}`)",
        f"- **Random Forest**: Val Acc `{summary['random_forest']['val']['accuracy']}` (F1 `{summary['random_forest']['val']['f1_macro']}`), Test Acc `{summary['random_forest']['test']['accuracy']}` (F1 `{summary['random_forest']['test']['f1_macro']}`)",
        f"- **PyTorch GRU**: Val Acc `{summary['gru']['val']['accuracy']}` (F1 `{summary['gru']['val']['f1_macro']}`), Test Acc `{summary['gru']['test']['accuracy']}` (F1 `{summary['gru']['test']['f1_macro']}`)",
        "",
        "## 4. Repetition Counter Summary",
        f"- {rep_status_line}",
        "",
        "## 5. Recommended Camera Orientation & Live Testing Instructions",
        "- **Orientation**: Stand **facing the webcam (`front` view)** ~2 meters away so both shoulders, elbows, wrists, and hips remain clearly visible throughout alternating curls.",
        "- **Launch**: Run `.\\.venv\\Scripts\\python.exe main.py`, press **`2`** to select Bicep Curls (`TRAINED MODEL` or `RULE FALLBACK` shown in HUD), press **`R`** to reset counts, and **`Q`** to exit.",
        "",
        "## 6. Key Limitations",
        "- Small sample size (`32` train / `8` val / `8` test videos) limits cross-subject generalization on the video-level classifier (`0.375` test accuracy); calibrated biomechanical rules inside `BicepCurlPostureAnalyzer` provide reliable real-time guardrails alongside the model.",
        "- Repetition annotations in `rep_annotations.csv` are currently `AUTO_PROPOSED` and require manual review via `training/annotate_bicep_curl_reps.py --review` before claiming independent repetition-count accuracy.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    res = generate_all_bicep_curl_reports()
    print("Generated all Bicep Curl reports under reports/BicepCurl/.")
    print("Synthetic rep eval:", res["synthetic_rep_eval"]["exact_accuracy"], "Held-out videos:", res["heldout_videos_processed"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
