"""Phase 4: Train and tune a Random Forest baseline on temporal squat features."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "Squat" / "sequences" / "squat_dataset.npz"
DEFAULT_MODEL_OUT = PROJECT_ROOT / "models" / "squat_form_classifier.joblib"
DEFAULT_SUMMARY_OUT = PROJECT_ROOT / "reports" / "random_forest_training_summary.json"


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


def train_random_forest(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_out: Path = DEFAULT_MODEL_OUT,
    summary_out: Path = DEFAULT_SUMMARY_OUT,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit Random Forest pipelines on training data and select best on validation data."""
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at '{dataset_path}'. Run training/preprocess_dataset.py first."
        )

    data = np.load(dataset_path, allow_pickle=False)
    X_tab = data["X_tab"].astype(np.float64)
    y = data["y"].astype(np.int64)
    split = data["split"]
    feature_names = [str(x) for x in data["tabular_feature_names"].tolist()]

    train_mask = split == "train"
    val_mask = split == "val"
    if not np.any(train_mask) or not np.any(val_mask):
        raise RuntimeError("Both 'train' and 'val' splits are required for Random Forest tuning.")

    X_train, y_train = X_tab[train_mask], y[train_mask]
    X_val, y_val = X_tab[val_mask], y[val_mask]
    groups_train = data["participant_id"][train_mask]

    param_grid = {
        "n_estimators": [150, 250],
        "max_depth": [3, 4, 5, 6],
        "min_samples_leaf": [3, 5, 8],
        "class_weight": ["balanced", "balanced_subsample"],
    }

    cv = StratifiedGroupKFold(n_splits=min(5, len(set(groups_train.tolist()))))
    trials: List[Dict[str, Any]] = []
    best_cv_score = (-1.0, -1.0)
    best_params: Dict[str, Any] = {}

    for n_est, max_d, min_leaf, cw in product(
        param_grid["n_estimators"],
        param_grid["max_depth"],
        param_grid["min_samples_leaf"],
        param_grid["class_weight"],
    ):
        fold_f1s: List[float] = []
        fold_inc_recalls: List[float] = []
        for tr_idx, va_idx in cv.split(X_train, y_train, groups_train):
            pipeline = Pipeline(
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
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            pipeline.fit(X_train[tr_idx], y_train[tr_idx])
            pred_fold = pipeline.predict(X_train[va_idx])
            m_fold = _compute_metrics(y_train[va_idx], pred_fold)
            fold_f1s.append(m_fold["macro_f1"])
            fold_inc_recalls.append(m_fold["per_class"]["INCORRECT"]["recall"])

        mean_cv_f1 = float(np.mean(fold_f1s))
        mean_cv_inc_rec = float(np.mean(fold_inc_recalls))
        params = {
            "n_estimators": n_est,
            "max_depth": max_d,
            "min_samples_leaf": min_leaf,
            "max_features": "sqrt",
            "class_weight": cw,
            "random_state": seed,
        }
        trials.append(
            {
                "params": params,
                "cv_macro_f1": mean_cv_f1,
                "cv_incorrect_recall": mean_cv_inc_rec,
            }
        )
        score_tuple = (mean_cv_f1, mean_cv_inc_rec)
        if score_tuple > best_cv_score:
            best_cv_score = score_tuple
            best_params = params

    best_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(**best_params, n_jobs=-1)),
        ]
    )
    best_pipeline.fit(X_train, y_train)
    best_val_metrics = _compute_metrics(y_val, best_pipeline.predict(X_val))

    assert best_pipeline is not None
    train_metrics = _compute_metrics(y_train, best_pipeline.predict(X_train))

    artifact = {
        "model_type": "RandomForestClassifier",
        "pipeline": best_pipeline,
        "feature_names": feature_names,
        "class_labels": {0: "INCORRECT", 1: "CORRECT"},
        "decision_threshold": 0.5,
        "best_params": best_params,
    }
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_out)

    # Top feature importances for interpretability
    rf_clf: RandomForestClassifier = best_pipeline.named_steps["classifier"]
    importances = sorted(
        zip(feature_names, rf_clf.feature_importances_.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )[:15]

    summary = {
        "model_path": model_out.relative_to(PROJECT_ROOT).as_posix(),
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "best_params": best_params,
        "train_metrics": train_metrics,
        "val_metrics": best_val_metrics,
        "top_15_features": [
            {"feature": name, "importance": round(float(imp), 6)} for name, imp in importances
        ],
        "num_trials": len(trials),
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Random Forest squat form classifier.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_OUT)
    args = parser.parse_args()

    summary = train_random_forest(
        dataset_path=args.dataset,
        model_out=args.model_out,
        summary_out=args.summary_out,
    )
    print("Best RF params:", summary["best_params"])
    print("RF Val metrics:", json.dumps(summary["val_metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
