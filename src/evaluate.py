"""
evaluate.py

Evaluation utilities that go beyond plain accuracy: confusion matrices,
precision/recall/F1, ROC-AUC, PR-AUC, threshold sweeps, and a simple
cost-based threshold optimizer.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def evaluate_model(model, X_test, y_test, threshold: float = 0.5) -> dict:
    """Compute the standard set of fraud-detection metrics at a given threshold."""
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    report = classification_report(y_test, predictions, output_dict=True)
    cm = confusion_matrix(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)

    return {
        "threshold": threshold,
        "precision_fraud": report["1"]["precision"],
        "recall_fraud": report["1"]["recall"],
        "f1_fraud": report["1"]["f1-score"],
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
    }


def print_evaluation(metrics: dict):
    cm = metrics["confusion_matrix"]
    print(f"Threshold: {metrics['threshold']:.2f}")
    print(f"Precision (fraud): {metrics['precision_fraud']:.4f}")
    print(f"Recall (fraud):    {metrics['recall_fraud']:.4f}")
    print(f"F1 (fraud):        {metrics['f1_fraud']:.4f}")
    print(f"ROC-AUC:           {metrics['roc_auc']:.4f}")
    print(f"PR-AUC:            {metrics['pr_auc']:.4f}")
    print("Confusion matrix (rows=actual, cols=predicted [normal, fraud]):")
    print(cm)


def plot_confusion_matrix(cm, out_path: str = "assets/confusion_matrix.png"):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Fraud"])
    ax.set_yticklabels(["Normal", "Fraud"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_precision_recall_curve(
    y_test, probabilities, out_path: str = "assets/precision_recall_curve.png"
):
    precision, recall, _ = precision_recall_curve(y_test, probabilities)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def threshold_sweep(y_test, probabilities, thresholds=None) -> pd.DataFrame:
    """Compute precision/recall/F1 across a range of thresholds."""
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)

    rows = []
    for t in thresholds:
        preds = (probabilities >= t).astype(int)
        tp = int(((preds == 1) & (y_test == 1)).sum())
        fp = int(((preds == 1) & (y_test == 0)).sum())
        fn = int(((preds == 0) & (y_test == 1)).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        rows.append(
            {
                "threshold": round(float(t), 2),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_positives": fp,
                "false_negatives": fn,
            }
        )

    return pd.DataFrame(rows)


def cost_based_threshold(
    y_test,
    probabilities,
    cost_false_negative: float = 500.0,
    cost_false_positive: float = 10.0,
    thresholds=None,
) -> pd.DataFrame:
    """Sweep thresholds and compute an estimated business cost for each.

    cost_false_negative: average $ lost when fraud is missed
    cost_false_positive: average $ (support/ops) cost of a false alarm
    """
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)

    rows = []
    for t in thresholds:
        preds = (probabilities >= t).astype(int)
        fp = int(((preds == 1) & (y_test == 0)).sum())
        fn = int(((preds == 0) & (y_test == 1)).sum())
        tp = int(((preds == 1) & (y_test == 1)).sum())

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        cost = fn * cost_false_negative + fp * cost_false_positive

        rows.append(
            {
                "threshold": round(float(t), 2),
                "fraud_recall": recall,
                "false_positives": fp,
                "false_negatives": fn,
                "estimated_cost": cost,
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values("estimated_cost")


if __name__ == "__main__":
    import joblib

    from src.preprocessing import prepare_dataset

    X_train, X_test, y_train, y_test, scaler = prepare_dataset()
    model = joblib.load("models/fraud_detector.pkl")

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = evaluate_model(model, X_test, y_test)
    print_evaluation(metrics)

    plot_confusion_matrix(metrics["confusion_matrix"])
    plot_precision_recall_curve(y_test, probabilities)

    print("\nThreshold sweep:")
    print(threshold_sweep(y_test, probabilities).to_string(index=False))

    print("\nCost-based threshold ranking (lowest cost first):")
    print(cost_based_threshold(y_test, probabilities).to_string(index=False))
