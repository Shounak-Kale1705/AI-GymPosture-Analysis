"""Phase 5: Train a PyTorch GRU temporal classifier on squat landmark/angle sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "Squat" / "sequences" / "squat_dataset.npz"
DEFAULT_MODEL_OUT = PROJECT_ROOT / "models" / "squat_form_gru.pth"
DEFAULT_SUMMARY_OUT = PROJECT_ROOT / "reports" / "gru_training_summary.json"


class SquatGRUClassifier(nn.Module):
    """Bidirectional/unidirectional GRU sequence classifier for squat form."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 48,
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
        out, _ = self.gru(x)  # (B, T, H)
        last_step = out[:, -1, :]
        mean_pool = torch.mean(out, dim=1)
        combined = self.norm(torch.cat([last_step, mean_pool], dim=-1))
        return self.head(combined)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec, rec, f1_cls, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": {
            "INCORRECT": {
                "precision": float(prec[0]),
                "recall": float(rec[0]),
                "f1": float(f1_cls[0]),
                "support": int(sup[0]),
            },
            "CORRECT": {
                "precision": float(prec[1]),
                "recall": float(rec[1]),
                "f1": float(f1_cls[1]),
                "support": int(sup[1]),
            },
        },
        "confusion_matrix_labels": ["INCORRECT", "CORRECT"],
        "confusion_matrix": cm,
    }


def train_gru_model(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_out: Path = DEFAULT_MODEL_OUT,
    summary_out: Path = DEFAULT_SUMMARY_OUT,
    epochs: int = 120,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    hidden_size: int = 48,
    num_layers: int = 2,
    dropout: float = 0.3,
    patience: int = 25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train GRU model using train split, early-stop on val split, and save checkpoint."""
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at '{dataset_path}'. Run training/preprocess_dataset.py first."
        )

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(dataset_path, allow_pickle=False)
    X_seq = data["X_seq"].astype(np.float32)
    y = data["y"].astype(np.int64)
    split = data["split"]
    feature_names = [str(x) for x in data["sequence_feature_names"].tolist()]

    train_mask = split == "train"
    val_mask = split == "val"
    if not np.any(train_mask) or not np.any(val_mask):
        raise RuntimeError("Both 'train' and 'val' splits are required for GRU training.")

    X_train_raw, y_train = X_seq[train_mask], y[train_mask]
    X_val_raw, y_val = X_seq[val_mask], y[val_mask]

    # Fit normalization strictly on training sequences.
    seq_mean = np.mean(X_train_raw, axis=(0, 1), keepdims=True).astype(np.float32)
    seq_std = np.std(X_train_raw, axis=(0, 1), keepdims=True).astype(np.float32)
    seq_std = np.where(seq_std < 1e-6, 1.0, seq_std).astype(np.float32)

    X_train = (X_train_raw - seq_mean) / seq_std
    X_val = (X_val_raw - seq_mean) / seq_std

    # Compute inverse-frequency class weights from training labels only.
    counts = np.bincount(y_train, minlength=2).astype(np.float32)
    total = float(np.sum(counts))
    weights = np.where(counts > 0, total / (2.0 * counts), 1.0).astype(np.float32)
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long, device=device)

    seq_len, num_features = X_train.shape[1], X_train.shape[2]
    model = SquatGRUClassifier(
        input_size=num_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        num_classes=2,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-3)

    best_val_loss = float("inf")
    best_val_f1 = -1.0
    best_epoch = 0
    best_state_dict = None
    best_val_metrics: Dict[str, Any] = {}
    epochs_without_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_x)

        train_loss = running_loss / float(len(train_ds))

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = float(criterion(val_logits, y_val_tensor).item())
            val_pred = torch.argmax(val_logits, dim=-1).cpu().numpy()

        val_metrics = _compute_metrics(y_val, val_pred)
        val_f1 = val_metrics["macro_f1"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_macro_f1": round(val_f1, 6),
                "val_accuracy": round(val_metrics["accuracy"], 6),
            }
        )

        # Select checkpoint maximizing validation macro F1, breaking ties by lower validation loss.
        improved = (val_f1 > best_val_f1 + 1e-4) or (
            abs(val_f1 - best_val_f1) <= 1e-4 and val_loss < best_val_loss - 1e-4
        )
        if improved:
            best_val_f1 = val_f1
            best_val_loss = min(best_val_loss, val_loss)
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                break

    assert best_state_dict is not None
    model.load_state_dict(best_state_dict)
    model.eval()
    with torch.no_grad():
        train_logits = model(torch.tensor(X_train, dtype=torch.float32, device=device))
        train_pred = torch.argmax(train_logits, dim=-1).cpu().numpy()
    train_metrics = _compute_metrics(y_train, train_pred)

    checkpoint = {
        "model_type": "SquatGRUClassifier",
        "state_dict": best_state_dict,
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

    summary = {
        "model_path": model_out.relative_to(PROJECT_ROOT).as_posix(),
        "device_used": str(device),
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "hyperparameters": checkpoint["hyperparameters"],
        "train_metrics": train_metrics,
        "val_metrics": best_val_metrics,
        "history": history,
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PyTorch GRU squat form classifier.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_OUT)
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()

    summary = train_gru_model(
        dataset_path=args.dataset,
        model_out=args.model_out,
        summary_out=args.summary_out,
        epochs=args.epochs,
    )
    print(f"GRU best epoch: {summary['best_epoch']} / {summary['epochs_ran']}")
    print("GRU Val metrics:", json.dumps(summary["val_metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
