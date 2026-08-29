"""
train.py

Trains several candidate fraud-detection models and saves the best one
(by PR-AUC) to disk, along with a comparison table of all candidates.

Usage:
    python -m src.train
    python -m src.train --resample smote
    python -m src.train --resample none --model xgboost
"""

import argparse
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.preprocessing import apply_smote, prepare_dataset, save_scaler

RANDOM_STATE = 42


def get_models(class_weight_balanced: bool = True):
    """Return a dict of candidate models to train and compare."""
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "weighted_logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced" if class_weight_balanced else None,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced" if class_weight_balanced else None,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
    except ImportError:
        print("xgboost not installed; skipping XGBoost model.")

    return models


def train_and_compare(
    data_path: str = "data/raw/creditcard.csv",
    resample: str = "none",
    model_dir: str = "models",
):
    """Train every candidate model and return a comparison DataFrame.

    resample: one of {"none", "smote"}
    """
    X_train, X_test, y_train, y_test, scaler = prepare_dataset(data_path)

    if resample == "smote":
        print("Applying SMOTE to the training set only...")
        X_train, y_train = apply_smote(X_train, y_train)
        print(f"Resampled training fraud rate: {pd.Series(y_train).mean():.4%}")

    models = get_models()
    results = []
    fitted_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]

        pr_auc = average_precision_score(y_test, probabilities)
        roc_auc = roc_auc_score(y_test, probabilities)

        results.append(
            {"model": name, "pr_auc": pr_auc, "roc_auc": roc_auc}
        )
        fitted_models[name] = model
        print(f"  {name}: PR-AUC={pr_auc:.4f}, ROC-AUC={roc_auc:.4f}")

    results_df = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
    best_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_name]

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(best_model, os.path.join(model_dir, "fraud_detector.pkl"))
    save_scaler(scaler, os.path.join(model_dir, "scaler.pkl"))
    results_df.to_csv(os.path.join(model_dir, "model_comparison.csv"), index=False)

    print(f"\nBest model: {best_name} (saved to {model_dir}/fraud_detector.pkl)")
    print(results_df.to_string(index=False))

    return results_df, best_model, best_name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train fraud detection models")
    parser.add_argument("--data", default="data/raw/creditcard.csv")
    parser.add_argument("--resample", default="none", choices=["none", "smote"])
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()

    train_and_compare(args.data, args.resample, args.model_dir)
