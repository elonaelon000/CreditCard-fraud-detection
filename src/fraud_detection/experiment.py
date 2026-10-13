"""Reproducible, leakage-conscious credit-card fraud experiment."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import chronological_split, load_dataset
from .features import MODEL_COLUMNS, make_features

PINK = "#E64291"
BLACK = "#171923"
GRAY = "#636B7B"
RANDOM_STATE = 42


def make_models() -> dict:
    """Two deliberately accessible models for a university comparison."""
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=1200, class_weight="balanced", random_state=RANDOM_STATE,
            )),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=14, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def best_f1_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    """Choose a classification threshold *only* using validation labels."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if not len(thresholds):
        return 0.5, 0.0
    f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    idx = int(np.argmax(f1_values))
    return float(thresholds[idx]), float(f1_values[idx])


def score_model(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    """Measure ranking and decision quality, including rare positive cases."""
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "average_precision_pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "accuracy": float(np.mean(y_true == predicted)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": float(threshold),
    }


def _plot_class_balance(df: pd.DataFrame, destination: Path) -> None:
    counts = df["Class"].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bars = ax.bar(["Legitimate", "Fraud"], counts, color=[BLACK, PINK], width=0.55)
    ax.bar_label(bars, fmt="{:,.0f}", padding=4)
    ax.set_ylabel("Transactions (logarithmic scale)")
    ax.set_yscale("log")
    ax.set_title("Severe class imbalance", loc="left", weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_pr_curves(y_val: np.ndarray, candidates: dict, destination: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, values in candidates.items():
        precision, recall, _ = precision_recall_curve(y_val, values["probabilities"])
        ax.plot(recall, precision, lw=2,
                label=f"{name.replace('_', ' ')} (AP={values['average_precision']:.3f})")
    ax.axhline(y_val.mean(), ls="--", c=GRAY, label="Validation fraud rate")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.set_title("Validation: precision-recall curves", loc="left", weight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion(metrics: dict, destination: Path) -> None:
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(6.3, 5))
    ax.imshow(cm, cmap="RdPu")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, f"{value:,}", ha="center", va="center", fontsize=15, weight="bold")
    ax.set_xticks([0, 1], ["Legitimate", "Fraud"])
    ax.set_yticks([0, 1], ["Legitimate", "Fraud"])
    ax.set(xlabel="Predicted", ylabel="Actual")
    ax.set_title("Untouched test: confusion matrix", loc="left", weight="bold")
    fig.tight_layout()
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_experiment(data_path: str | Path, output_dir: str | Path) -> dict:
    """Train on past rows, select using validation, evaluate test once.

    No results are produced without the authentic ULB dataset supplied by user.
    """
    df, audit = load_dataset(data_path)
    train, validation, test = chronological_split(df)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _plot_class_balance(df, out / "class_balance.png")

    x_train, y_train = make_features(train), train["Class"].to_numpy().astype(int)
    x_val, y_val = make_features(validation), validation["Class"].to_numpy().astype(int)
    x_test, y_test = make_features(test), test["Class"].to_numpy().astype(int)

    candidates = {}
    for name, model in make_models().items():
        print(f"Training {name} ...")
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_val)[:, 1]
        threshold, validation_f1 = best_f1_threshold(y_val, scores)
        candidates[name] = {
            "model": model,
            "probabilities": scores,
            "average_precision": float(average_precision_score(y_val, scores)),
            "best_validation_f1": validation_f1,
            "threshold": threshold,
        }

    # Model ranking is based on validation AP. The test labels do not enter selection.
    winner = max(candidates, key=lambda name: candidates[name]["average_precision"])
    selected = candidates[winner]
    _plot_pr_curves(y_val, candidates, out / "validation_pr_curves.png")

    test_scores = selected["model"].predict_proba(x_test)[:, 1]
    test_metrics = score_model(y_test, test_scores, selected["threshold"])
    naive_metrics = score_model(y_test, np.zeros(len(y_test)), 0.5)
    _plot_confusion(test_metrics, out / "test_confusion_matrix.png")
    pd.DataFrame({
        "Time": test["Time"].to_numpy(),
        "Amount": test["Amount"].to_numpy(),
        "actual_class": y_test,
        "model_score": test_scores,
        "predicted_class": (test_scores >= selected["threshold"]).astype(int),
    }).to_csv(out / "test_predictions.csv", index=False)
    joblib.dump(selected["model"], out / "selected_model.joblib")

    result = {
        "dataset_audit": audit,
        "method": "Chronological train (60%) / validation (20%) / test (20%) after exact deduplication",
        "features": MODEL_COLUMNS,
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
        "split_fraud_counts": {"train": int(y_train.sum()), "validation": int(y_val.sum()), "test": int(y_test.sum())},
        "candidate_validation_metrics": {
            name: {
                "average_precision_pr_auc": v["average_precision"],
                "best_validation_f1": v["best_validation_f1"],
                "threshold_chosen_on_validation": v["threshold"],
            } for name, v in candidates.items()
        },
        "chosen_model": winner,
        "test_metrics": test_metrics,
        "always_legitimate_test_baseline": naive_metrics,
        "selection_rule": "Highest validation average precision; threshold maximizes validation F1",
        "limitations": "Two days of historical, anonymized transactions; not production-ready or calibrated risk",
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result
