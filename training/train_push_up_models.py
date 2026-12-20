"""Phase 4-8: Train RF & PyTorch GRU for Push-Ups, evaluate on held-out participants, and save reports."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "PushUp" / "sequences" / "push_up_dataset.npz"
DEFAULT_SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "PushUp" / "splits.json"
DEFAULT_RF_OUT = PROJECT_ROOT / "models" / "push_up_form_classifier.joblib"
DEFAULT_GRU_OUT = PROJECT_ROOT / "models" / "push_up_gru.pth"
DEFAULT_META_OUT = PROJECT_ROOT / "models" / "push_up_metadata.json"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports" / "PushUp"


class PushUpGRUClassifier(nn.Module):
    """Compact PyTorch GRU temporal classifier for side-view push-up sequences."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_step = out[:, -1, :]
        mean_pool = torch.mean(out, dim=1)
        combined = self.norm(torch.cat([last_step, mean_pool], dim=-1))
        return self.head(combined)


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute accuracy, balanced accuracy, macro metrics, per-class stats, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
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
        "balanced_accuracy": round(bal_acc, 4),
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


def _train_rf(
    X_tab: np.ndarray,
    y: np.ndarray,
    split: np.ndarray,
    participants: np.ndarray,
    feature_names: List[str],
    model_out: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tr_mask = split == "train"
    va_mask = split == "val"
    te_mask = split == "test"

    X_train, y_train, g_train = X_tab[tr_mask], y[tr_mask], participants[tr_mask]
    X_val, y_val = X_tab[va_mask], y[va_mask]
    X_test, y_test = X_tab[te_mask], y[te_mask]

    cv = StratifiedGroupKFold(n_splits=min(4, len(set(g_train.tolist()))))
    best_cv_score = (-1.0, -1.0)
    best_params: Dict[str, Any] = {}
    trials = 0

    for n_est, max_d, min_leaf, cw in product(
        [100, 200],
        [3, 5, 7],
        [2, 3, 4],
        ["balanced", "balanced_subsample"],
    ):
        trials += 1
        fold_f1s: List[float] = []
        fold_inc_rec: List[float] = []
        for tr_i, va_i in cv.split(X_train, y_train, g_train):
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=n_est,
                            max_depth=max_d,
                            min_samples_leaf=min_leaf,
                            max_features="sqrt",
                            class_weight=cw,
                            random_state=seed,
                            n_jobs=1,
                        ),
                    ),
                ]
            )
            pipe.fit(X_train[tr_i], y_train[tr_i])
            pred = pipe.predict(X_train[va_i])
            m = compute_classification_metrics(y_train[va_i], pred)
            fold_f1s.append(m["f1_macro"])
            fold_inc_rec.append(m["per_class"]["INCORRECT"]["recall"])

        score = (float(np.mean(fold_f1s)), float(np.mean(fold_inc_rec)))
        if score > best_cv_score:
            best_cv_score = score
            best_params = {
                "n_estimators": n_est,
                "max_depth": max_d,
                "min_samples_leaf": min_leaf,
                "max_features": "sqrt",
                "class_weight": cw,
                "random_state": seed,
            }

    best_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(**best_params, n_jobs=1)),
        ]
    )
    best_pipeline.fit(X_train, y_train)
    duration_sec = time.perf_counter() - t0

    artifact = {
        "exercise": "PUSH-UP",
        "model_type": "RandomForestClassifier",
        "pipeline": best_pipeline,
        "feature_names": feature_names,
        "class_labels": {0: "INCORRECT", 1: "CORRECT"},
        "decision_threshold": 0.5,
        "best_params": best_params,
    }
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_out)

    clf: RandomForestClassifier = best_pipeline.named_steps["classifier"]
    top_features = [
        {"feature": name, "importance": round(float(imp), 6)}
        for name, imp in sorted(
            zip(feature_names, clf.feature_importances_.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )[:15]
    ]

    return {
        "model_path": model_out.relative_to(PROJECT_ROOT).as_posix(),
        "training_duration_sec": round(duration_sec, 3),
        "num_trials": trials,
        "best_params": best_params,
        "cv_macro_f1": round(best_cv_score[0], 4),
        "train": compute_classification_metrics(y_train, best_pipeline.predict(X_train)),
        "val": compute_classification_metrics(y_val, best_pipeline.predict(X_val)),
        "test": compute_classification_metrics(y_test, best_pipeline.predict(X_test)),
        "top_15_features": top_features,
    }


def _train_gru(
    X_seq: np.ndarray,
    y: np.ndarray,
    split: np.ndarray,
    feature_names: List[str],
    model_out: Path,
    epochs: int = 120,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    hidden_size: int = 32,
    num_layers: int = 2,
    dropout: float = 0.3,
    patience: int = 25,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_mask = split == "train"
    va_mask = split == "val"
    te_mask = split == "test"

    X_tr_raw, y_train = X_seq[tr_mask], y[tr_mask]
    X_va_raw, y_val = X_seq[va_mask], y[va_mask]
    X_te_raw, y_test = X_seq[te_mask], y[te_mask]

    seq_mean = np.mean(X_tr_raw, axis=(0, 1), keepdims=True).astype(np.float32)
    seq_std = np.std(X_tr_raw, axis=(0, 1), keepdims=True).astype(np.float32)
    seq_std = np.where(seq_std < 1e-6, 1.0, seq_std).astype(np.float32)

    X_train = (X_tr_raw - seq_mean) / seq_std
    X_val = (X_va_raw - seq_mean) / seq_std
    X_test = (X_te_raw - seq_mean) / seq_std

    counts = np.bincount(y_train, minlength=2).astype(np.float32)
    weights = np.where(counts > 0, float(np.sum(counts)) / (2.0 * counts), 1.0).astype(np.float32)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)

    seq_len, num_features = X_train.shape[1], X_train.shape[2]
    model = PushUpGRUClassifier(
        input_size=num_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        num_classes=2,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-3)

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)
        train_loss = running_loss / float(len(train_ds))

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_pred = torch.argmax(val_logits, dim=-1).cpu().numpy()
        val_m = compute_classification_metrics(y_val, val_pred)
        val_f1 = val_m["f1_macro"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_macro_f1": round(val_f1, 6),
                "val_accuracy": round(val_m["accuracy"], 6),
            }
        )

        improved = (val_f1 > best_val_f1 + 1e-4) or (
            abs(val_f1 - best_val_f1) <= 1e-4 and val_loss < best_val_loss - 1e-4
        )
        if improved:
            best_val_f1 = val_f1
            best_val_loss = min(best_val_loss, val_loss)
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tr_pred = torch.argmax(model(torch.tensor(X_train, dtype=torch.float32, device=device)), dim=-1).cpu().numpy()
        va_pred = torch.argmax(model(X_val_t), dim=-1).cpu().numpy()
        te_pred = torch.argmax(model(torch.tensor(X_test, dtype=torch.float32, device=device)), dim=-1).cpu().numpy()

    duration_sec = time.perf_counter() - t0
    checkpoint = {
        "exercise": "PUSH-UP",
        "model_type": "PushUpGRUClassifier",
        "state_dict": best_state,
        "model_config": {
            "input_size": num_features,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "num_classes": 2,
        },
        "sequence_length": seq_len,
        "feature_names": feature_names,
        "class_labels": {0: "INCORRECT", 1: "CORRECT"},
        "seq_mean": seq_mean,
        "seq_std": seq_std,
        "best_epoch": best_epoch,
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "patience": patience,
            "weight_decay": 1e-3,
            "seed": seed,
        },
    }
    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, model_out)

    return {
        "model_path": model_out.relative_to(PROJECT_ROOT).as_posix(),
        "device_used": str(device),
        "training_duration_sec": round(duration_sec, 3),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "hyperparameters": checkpoint["hyperparameters"],
        "train": compute_classification_metrics(y_train, tr_pred),
        "val": compute_classification_metrics(y_val, va_pred),
        "test": compute_classification_metrics(y_test, te_pred),
        "history": history,
    }


def _generate_charts_and_reports(
    reports_dir: Path,
    summary: Dict[str, Any],
    splits_meta: Dict[str, Any],
    seq_names: List[str],
    tab_names: List[str],
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    rf = summary["random_forest"]
    gru = summary["gru"]
    sel_key = "gru" if summary["selected_model_type"] == "PushUpGRUClassifier" else "random_forest"
    selected_label = "PyTorch GRU" if sel_key == "gru" else "Random Forest"

    # 1. Confusion matrix chart (test set for RF vs GRU)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (title, m) in zip(axes, (("Random Forest (Test)", rf["test"]), ("PyTorch GRU (Test)", gru["test"]))):
        cm = np.array(m["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["INCORRECT", "CORRECT"])
        ax.set_yticklabels(["INCORRECT", "CORRECT"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="black", fontsize=12)
    plt.tight_layout()
    plt.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. GRU training vs validation loss curve
    hist = gru["history"]
    epochs = [h["epoch"] for h in hist]
    tr_loss = [h["train_loss"] for h in hist]
    va_loss = [h["val_loss"] for h in hist]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, tr_loss, label="Train Loss")
    ax.plot(epochs, va_loss, label="Validation Loss")
    ax.axvline(gru["best_epoch"], color="green", linestyle="--", label=f"Best Epoch ({gru['best_epoch']})")
    ax.set_title("Push-Up GRU Training vs Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted Cross-Entropy Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "gru_loss_curve.png", dpi=150)
    plt.close(fig)

    # 3. Class distribution across splits
    split_names = ["train", "val", "test"]
    inc_counts = [splits_meta["splits"][s]["class_distribution"].get("INCORRECT", 0) for s in split_names]
    cor_counts = [splits_meta["splits"][s]["class_distribution"].get("CORRECT", 0) for s in split_names]
    x = np.arange(len(split_names))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.18, inc_counts, width=0.36, label="INCORRECT", color="#d9534f")
    ax.bar(x + 0.18, cor_counts, width=0.36, label="CORRECT", color="#5cb85c")
    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in split_names])
    ax.set_ylabel("Segmented Cycles")
    ax.set_title("Push-Up Cycle Distribution Across Participant Splits")
    ax.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Model comparison chart (Test Accuracy, Macro F1, Balanced Acc, INCORRECT Recall)
    metrics_keys = [
        ("Accuracy", "accuracy"),
        ("Balanced Acc", "balanced_accuracy"),
        ("Macro F1", "f1_macro"),
    ]
    rf_vals = [rf["test"][k] for _, k in metrics_keys] + [rf["test"]["per_class"]["INCORRECT"]["recall"]]
    gru_vals = [gru["test"][k] for _, k in metrics_keys] + [gru["test"]["per_class"]["INCORRECT"]["recall"]]
    labels = [name for name, _ in metrics_keys] + ["INCORRECT Recall"]
    xm = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(xm - 0.18, rf_vals, width=0.36, label="Random Forest")
    ax.bar(xm + 0.18, gru_vals, width=0.36, label="PyTorch GRU")
    ax.set_xticks(xm)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Push-Up Test Set Comparison: Random Forest vs PyTorch GRU")
    ax.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # CSV export
    csv_path = reports_dir / "evaluation_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "split",
                "accuracy",
                "balanced_accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "incorrect_precision",
                "incorrect_recall",
                "correct_precision",
                "correct_recall",
            ]
        )
        for mname, mres in (("RandomForest", rf), ("PyTorchGRU", gru)):
            for sp in ("train", "val", "test"):
                sm = mres[sp]
                writer.writerow(
                    [
                        mname,
                        sp,
                        sm["accuracy"],
                        sm["balanced_accuracy"],
                        sm["precision_macro"],
                        sm["recall_macro"],
                        sm["f1_macro"],
                        sm["per_class"]["INCORRECT"]["precision"],
                        sm["per_class"]["INCORRECT"]["recall"],
                        sm["per_class"]["CORRECT"]["precision"],
                        sm["per_class"]["CORRECT"]["recall"],
                    ]
                )

    # Training report
    tr_lines = [
        "# Push-Up Model Training Report",
        "",
        "## 1. Preprocessing & Feature Extraction",
        f"- Extracted {splits_meta['total_extracted_cycles']} segmented push-up cycles from {splits_meta['total_clean_side_videos']} clean side-view videos ({splits_meta['excluded_videos_count']} excluded).",
        f"- Temporal sequence tensor shape: `{splits_meta['sequence_shape']}` ({len(seq_names)} normalized per-frame features resampled to 32 steps).",
        f"- Tabular sequence-summary shape: `{splits_meta['tabular_shape']}` ({len(tab_names)} cycle-level features).",
        f"- Weak supervision caveat: {splits_meta['weak_supervision_note']}",
        "",
        "## 2. Participant-Wise Splits",
        "| Split | Participants | Videos | Cycles | Class Distribution |",
        "|---|---:|---:|---:|---|",
    ]
    for sp in ("train", "val", "test"):
        info = splits_meta["splits"][sp]
        tr_lines.append(
            f"| {sp} | {info['participant_count']} | {info['video_count']} | {info['cycle_count']} | {info['class_distribution']} |"
        )
    tr_lines.extend(
        [
            "",
            "## 3. Model Configurations & Training",
            f"- **Random Forest**: Grid search ({rf['num_trials']} trials) with inner `StratifiedGroupKFold`; best params `{rf['best_params']}`; inner CV macro F1 `{rf['cv_macro_f1']:.4f}`; duration `{rf['training_duration_sec']}s`.",
            f"- **PyTorch GRU**: 2-layer GRU (`hidden_size=32`, `dropout=0.3`, Adam `lr=1e-3`, `weight_decay=1e-3`); best epoch `{gru['best_epoch']}` / `{gru['epochs_ran']}`; duration `{gru['training_duration_sec']}s` on `{gru['device_used']}`.",
            "",
            "## 4. Model Selection",
            f"- **Selected Model**: `{summary['selected_model_type']}` -> `{summary['selected_model_path']}`",
            f"- Reason: {summary['selection_reason']}",
        ]
    )
    (reports_dir / "training_report.md").write_text("\n".join(tr_lines), encoding="utf-8")

    # Posture evaluation report
    eval_lines = [
        "# Push-Up Posture Classification Evaluation Report",
        "",
        "## Model Comparison (Held-Out Validation & Test)",
        "| Model | Split | Accuracy | Balanced Acc | Macro Prec | Macro Rec | Macro F1 | INCORRECT Recall | CORRECT Recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, mres in (("Random Forest", rf), ("PyTorch GRU", gru)):
        for sp in ("val", "test"):
            sm = mres[sp]
            eval_lines.append(
                f"| {mname} | {sp} | {sm['accuracy']:.4f} | {sm['balanced_accuracy']:.4f} | "
                f"{sm['precision_macro']:.4f} | {sm['recall_macro']:.4f} | {sm['f1_macro']:.4f} | "
                f"{sm['per_class']['INCORRECT']['recall']:.4f} | {sm['per_class']['CORRECT']['recall']:.4f} |"
            )
    eval_lines.extend(
        [
            "",
            "## Confusion Matrices (Test Set)",
            f"- Random Forest: `{rf['test']['confusion_matrix']}` (rows=true `[INCORRECT, CORRECT]`, cols=pred)",
            f"- PyTorch GRU: `{gru['test']['confusion_matrix']}`",
            "",
            "## Visualizations",
            "- `reports/PushUp/confusion_matrix.png`",
            "- `reports/PushUp/gru_loss_curve.png`",
            "- `reports/PushUp/class_distribution.png`",
            "- `reports/PushUp/model_comparison.png`",
            "",
            "## Known Limitations",
            "- Weak supervision: cycle labels are inherited from Fitness-7 video-level good/bad tags.",
            "- Small participant sample size (3–4 participants in val/test splits can cause variance across splits).",
            "- Side-profile viewpoint requirement: webcam users must perform push-ups in side profile.",
        ]
    )
    (reports_dir / "posture_evaluation.md").write_text("\n".join(eval_lines), encoding="utf-8")

    # Final model report
    sel_res = summary[sel_key]
    final_lines = [
        "# Push-Up Final Model Report",
        "",
        f"- **Selected Model**: {selected_label} (`{summary['selected_model_path']}`)",
        f"- **Selection Criterion (Held-Out Validation)**: {summary['selection_reason']}",
        f"- **Test Performance**: Accuracy `{sel_res['test']['accuracy']:.4f}`, Macro F1 `{sel_res['test']['f1_macro']:.4f}`, "
        f"INCORRECT Recall `{sel_res['test']['per_class']['INCORRECT']['recall']:.4f}`, "
        f"CORRECT Recall `{sel_res['test']['per_class']['CORRECT']['recall']:.4f}`.",
        "- **Recommended Webcam Orientation**: Side profile on the floor so shoulder, elbow, wrist, hip, and ankle remain visible.",
        "- **Integration Note**: Integrated into `PushUpPostureAnalyzer` with `RULE_BASED_FALLBACK` if the artifact is missing or fails to load.",
    ]
    (reports_dir / "final_model_report.md").write_text("\n".join(final_lines), encoding="utf-8")


def train_and_select_pushup_models(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    rf_out: Path = DEFAULT_RF_OUT,
    gru_out: Path = DEFAULT_GRU_OUT,
    meta_out: Path = DEFAULT_META_OUT,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> Dict[str, Any]:
    """Train RF and GRU, select winner strictly by validation set, save artifacts & reports."""
    data = np.load(dataset_path, allow_pickle=False)
    X_tab = data["X_tab"].astype(np.float64)
    X_seq = data["X_seq"].astype(np.float32)
    y = data["y"].astype(np.int64)
    split = data["split"]
    participants = data["participant_id"]
    tab_names = [str(x) for x in data["tabular_feature_names"].tolist()]
    seq_names = [str(x) for x in data["sequence_feature_names"].tolist()]
    splits_meta = json.loads(splits_path.read_text(encoding="utf-8"))

    rf_res = _train_rf(X_tab, y, split, participants, tab_names, rf_out)
    gru_res = _train_gru(X_seq, y, split, seq_names, gru_out)

    rf_val = rf_res["val"]
    gru_val = gru_res["val"]
    rf_score = (rf_val["f1_macro"], rf_val["per_class"]["INCORRECT"]["recall"], rf_val["accuracy"])
    gru_score = (gru_val["f1_macro"], gru_val["per_class"]["INCORRECT"]["recall"], gru_val["accuracy"])

    if gru_score > rf_score:
        selected_type = "PushUpGRUClassifier"
        selected_path = gru_res["model_path"]
        selection_reason = (
            f"PyTorch GRU outperformed Random Forest on held-out validation "
            f"(macro F1 {gru_val['f1_macro']:.4f} vs {rf_val['f1_macro']:.4f}, "
            f"INCORRECT recall {gru_val['per_class']['INCORRECT']['recall']:.4f} vs "
            f"{rf_val['per_class']['INCORRECT']['recall']:.4f})."
        )
    else:
        selected_type = "RandomForestClassifier"
        selected_path = rf_res["model_path"]
        selection_reason = (
            f"Random Forest matched or outperformed PyTorch GRU on held-out validation "
            f"(macro F1 {rf_val['f1_macro']:.4f} vs {gru_val['f1_macro']:.4f}, "
            f"INCORRECT recall {rf_val['per_class']['INCORRECT']['recall']:.4f} vs "
            f"{gru_val['per_class']['INCORRECT']['recall']:.4f})."
        )

    rf_pipe = joblib.load(rf_out)["pipeline"]
    scaler = rf_pipe.named_steps["scaler"]
    gru_ckpt = torch.load(gru_out, map_location="cpu", weights_only=False)

    metadata = {
        "exercise_name": "PUSH-UP",
        "selected_model_type": selected_type,
        "selected_model_path": selected_path,
        "selection_reason": selection_reason,
        "available_models": {
            "RandomForestClassifier": rf_res["model_path"],
            "PushUpGRUClassifier": gru_res["model_path"],
        },
        "class_labels": {"0": "INCORRECT", "1": "CORRECT"},
        "sequence_feature_names": seq_names,
        "tabular_feature_names": tab_names,
        "sequence_length": int(X_seq.shape[1]),
        "camera_viewpoint": "side",
        "dataset_version": "Fitness-7 (Push-Up, side-view, deduplicated & conflict-filtered)",
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "normalization_parameters": {
            "coordinate_normalization": "Hip-centered, shoulder-to-hip scaled, aspect-ratio corrected",
            "rf_scaler_mean": scaler.mean_.tolist(),
            "rf_scaler_scale": scaler.scale_.tolist(),
            "gru_seq_mean": np.asarray(gru_ckpt["seq_mean"]).reshape(-1).tolist(),
            "gru_seq_std": np.asarray(gru_ckpt["seq_std"]).reshape(-1).tolist(),
        },
        "training_participant_split": splits_meta["splits"],
        "evaluation_metrics": {
            "RandomForestClassifier": {k: rf_res[k] for k in ("best_params", "train", "val", "test")},
            "PushUpGRUClassifier": {k: gru_res[k] for k in ("best_epoch", "hyperparameters", "train", "val", "test")},
        },
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    summary = {
        "selected_model_type": selected_type,
        "selected_model_path": selected_path,
        "selection_reason": selection_reason,
        "splits": splits_meta["splits"],
        "random_forest": rf_res,
        "gru": gru_res,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _generate_charts_and_reports(reports_dir, summary, splits_meta, seq_names, tab_names)
    return summary


def main() -> int:
    summary = train_and_select_pushup_models()
    print("Selected:", summary["selected_model_type"], "->", summary["selected_model_path"])
    print("RF val/test:", summary["random_forest"]["val"]["accuracy"], summary["random_forest"]["test"]["accuracy"])
    print("GRU val/test:", summary["gru"]["val"]["accuracy"], summary["gru"]["test"]["accuracy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
