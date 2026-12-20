"""Phase 6 & 7: Evaluate Random Forest and GRU models on held-out splits and save metadata."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.inference_utils import (
    SEQUENCE_FEATURE_NAMES,
    SEQUENCE_LENGTH,
    TABULAR_FEATURE_NAMES,
)
from training.train_gru import SquatGRUClassifier


DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "Squat" / "sequences" / "squat_dataset.npz"
DEFAULT_SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "Squat" / "splits.json"
DEFAULT_RF_PATH = PROJECT_ROOT / "models" / "squat_form_classifier.joblib"
DEFAULT_GRU_PATH = PROJECT_ROOT / "models" / "squat_form_gru.pth"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "squat_model_metadata.json"
DEFAULT_REPORT_MD_PATH = PROJECT_ROOT / "reports" / "model_evaluation_report.md"
DEFAULT_REPORT_JSON_PATH = PROJECT_ROOT / "reports" / "model_evaluation_summary.json"


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec, rec, f1_cls, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(macro_prec), 4),
        "recall_macro": round(float(macro_rec), 4),
        "f1_macro": round(float(macro_f1), 4),
        "f1_weighted": round(weighted_f1, 4),
        "per_class": {
            "INCORRECT": {
                "precision": round(float(prec[0]), 4),
                "recall": round(float(rec[0]), 4),
                "f1": round(float(f1_cls[0]), 4),
                "support": int(sup[0]),
            },
            "CORRECT": {
                "precision": round(float(prec[1]), 4),
                "recall": round(float(rec[1]), 4),
                "f1": round(float(f1_cls[1]), 4),
                "support": int(sup[1]),
            },
        },
        "confusion_matrix_labels": ["INCORRECT", "CORRECT"],
        "confusion_matrix": cm,
    }


def _evaluate_rf(rf_path: Path, X_tab: np.ndarray, y: np.ndarray, split: np.ndarray) -> Dict[str, Any]:
    artifact = joblib.load(rf_path)
    pipeline = artifact["pipeline"]
    results: Dict[str, Any] = {"best_params": artifact.get("best_params", {})}
    for split_name in ("train", "val", "test"):
        mask = split == split_name
        pred = pipeline.predict(X_tab[mask].astype(np.float64))
        results[split_name] = _compute_metrics(y[mask], pred)
    return results


def _evaluate_gru(gru_path: Path, X_seq: np.ndarray, y: np.ndarray, split: np.ndarray) -> Dict[str, Any]:
    ckpt = torch.load(gru_path, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    model = SquatGRUClassifier(
        input_size=int(cfg["input_size"]),
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg["dropout"]),
        num_classes=int(cfg["num_classes"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    seq_mean = np.asarray(ckpt["seq_mean"], dtype=np.float32)
    seq_std = np.asarray(ckpt["seq_std"], dtype=np.float32)

    results: Dict[str, Any] = {
        "best_epoch": int(ckpt.get("best_epoch", 0)),
        "hyperparameters": ckpt.get("hyperparameters", {}),
    }
    with torch.no_grad():
        for split_name in ("train", "val", "test"):
            mask = split == split_name
            x_norm = (X_seq[mask] - seq_mean) / seq_std
            logits = model(torch.tensor(x_norm, dtype=torch.float32))
            pred = torch.argmax(logits, dim=-1).numpy()
            results[split_name] = _compute_metrics(y[mask], pred)
    return results


def evaluate_all_models(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    rf_path: Path = DEFAULT_RF_PATH,
    gru_path: Path = DEFAULT_GRU_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    report_md_path: Path = DEFAULT_REPORT_MD_PATH,
    report_json_path: Path = DEFAULT_REPORT_JSON_PATH,
) -> Dict[str, Any]:
    """Evaluate RF and GRU on val and test splits, select winner on val, and write metadata."""
    data = np.load(dataset_path, allow_pickle=False)
    X_tab = data["X_tab"]
    X_seq = data["X_seq"]
    y = data["y"].astype(np.int64)
    split = data["split"]

    splits_meta = json.loads(splits_path.read_text(encoding="utf-8"))

    rf_eval = _evaluate_rf(rf_path, X_tab, y, split) if rf_path.is_file() else None
    gru_eval = _evaluate_gru(gru_path, X_seq, y, split) if gru_path.is_file() else None

    if rf_eval is None and gru_eval is None:
        raise FileNotFoundError("Neither Random Forest nor GRU model artifacts were found.")

    candidates = []
    if rf_eval is not None:
        val_m = rf_eval["val"]
        candidates.append(
            (
                (val_m["f1_macro"], val_m["per_class"]["INCORRECT"]["recall"], val_m["accuracy"]),
                "RandomForestClassifier",
                rf_path.relative_to(PROJECT_ROOT).as_posix(),
                rf_eval,
            )
        )
    if gru_eval is not None:
        val_m = gru_eval["val"]
        candidates.append(
            (
                (val_m["f1_macro"], val_m["per_class"]["INCORRECT"]["recall"], val_m["accuracy"]),
                "SquatGRUClassifier",
                gru_path.relative_to(PROJECT_ROOT).as_posix(),
                gru_eval,
            )
        )

    _, selected_type, selected_rel_path, selected_eval = max(candidates, key=lambda item: item[0])

    metadata = {
        "selected_model_type": selected_type,
        "selected_model_path": selected_rel_path,
        "available_models": {
            "RandomForestClassifier": rf_path.relative_to(PROJECT_ROOT).as_posix() if rf_eval else None,
            "SquatGRUClassifier": gru_path.relative_to(PROJECT_ROOT).as_posix() if gru_eval else None,
        },
        "class_labels": {"0": "INCORRECT", "1": "CORRECT"},
        "sequence_feature_names": list(SEQUENCE_FEATURE_NAMES),
        "tabular_feature_names": list(TABULAR_FEATURE_NAMES),
        "sequence_length": SEQUENCE_LENGTH,
        "normalization_method": (
            "Hip-centered, limb-chain-scale-normalized (|shoulder-hip|+|hip-knee|+|knee-ankle|), "
            "pixel-aspect-ratio corrected, and horizontal facing-direction canonicalized"
        ),
        "camera_viewpoint": "side",
        "training_dataset": "Fitness-7 (Squat, side-view, deduplicated and conflict-filtered)",
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "splits_summary": splits_meta["splits"],
        "evaluation_metrics": {
            "RandomForestClassifier": rf_eval,
            "SquatGRUClassifier": gru_eval,
        },
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    eval_summary = {
        "selected_model_type": selected_type,
        "selected_model_path": selected_rel_path,
        "selection_criterion": "Held-out validation (macro F1, INCORRECT-class recall, accuracy)",
        "splits_summary": splits_meta["splits"],
        "random_forest": rf_eval,
        "gru": gru_eval,
        "selected_test_metrics": selected_eval["test"],
    }
    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    _write_evaluation_markdown(report_md_path, eval_summary, splits_meta)
    return eval_summary


def _write_evaluation_markdown(report_path: Path, summary: Dict[str, Any], splits_meta: dict) -> None:
    lines = [
        "# Squat Form Classifier Evaluation Report",
        "",
        f"- **Selected Model (by Validation Performance)**: `{summary['selected_model_type']}` (`{summary['selected_model_path']}`)",
        f"- **Selection Criterion**: {summary['selection_criterion']}",
        "",
        "## Participant-Independent Dataset Splits",
        "",
        "| Split | Participants | Videos | Rep Cycles | Class Distribution |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for name in ("train", "val", "test"):
        sp = splits_meta["splits"][name]
        lines.append(
            f"| `{name}` | {sp['participant_count']} (`{', '.join(sp['participants'])}`) | "
            f"{sp['video_count']} | {sp['cycle_count']} | `{sp['class_distribution']}` |"
        )

    lines.extend(
        [
            "",
            "## Validation vs. Held-Out Test Comparison",
            "",
            "| Model | Split | Accuracy | Macro Precision | Macro Recall | Macro F1 | INCORRECT Precision | INCORRECT Recall | CORRECT Precision | CORRECT Recall | Confusion Matrix `[INC, COR]` |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for model_label, key in (("Random Forest", "random_forest"), ("PyTorch GRU", "gru")):
        eval_obj = summary.get(key)
        if not eval_obj:
            continue
        for sp_name in ("val", "test"):
            m = eval_obj[sp_name]
            inc = m["per_class"]["INCORRECT"]
            cor = m["per_class"]["CORRECT"]
            lines.append(
                f"| {model_label} | `{sp_name}` | {m['accuracy']:.4f} | {m['precision_macro']:.4f} | "
                f"{m['recall_macro']:.4f} | {m['f1_macro']:.4f} | {inc['precision']:.4f} | {inc['recall']:.4f} | "
                f"{cor['precision']:.4f} | {cor['recall']:.4f} | `{m['confusion_matrix']}` |"
            )

    lines.extend(
        [
            "",
            "## Key Limitations & Generalization Caveats",
            "- **Small sample size**: Side-view clean subset contains limited participants across train/val/test.",
            "- **Weakly supervised segment labels**: Repetition cycles inherit the parent video's `good`/`bad` label; an individual clean rep inside a `bad` video (or vice versa) introduces label noise.",
            "- **Viewpoint constraint**: Trained exclusively on side-view squat videos (`side`); front or diagonal webcam angles are out-of-distribution.",
            "- **Domain shift**: Fitness-7 clips are 15 FPS portrait videos; live webcams may differ in resolution, frame rate, lighting, and camera lens distortion.",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    summary = evaluate_all_models()
    print("Selected model:", summary["selected_model_type"], "->", summary["selected_model_path"])
    print("Test metrics:", json.dumps(summary["selected_test_metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
