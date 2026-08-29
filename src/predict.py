"""
predict.py

Loads the trained model and scaler, and exposes a simple function for
scoring a single transaction (as used by the Streamlit app and the API).
"""

import os

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.getenv("FRAUD_MODEL_PATH", "models/fraud_detector.pkl")
SCALER_PATH = os.getenv("FRAUD_SCALER_PATH", "models/scaler.pkl")

_model = None
_scaler = None


def _load_artifacts():
    global _model, _scaler
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"No trained model found at '{MODEL_PATH}'. Run `python -m src.train` first."
            )
        _model = joblib.load(MODEL_PATH)
    if _scaler is None:
        if not os.path.exists(SCALER_PATH):
            raise FileNotFoundError(
                f"No fitted scaler found at '{SCALER_PATH}'. Run `python -m src.train` first."
            )
        _scaler = joblib.load(SCALER_PATH)
    return _model, _scaler


def risk_level(probability: float) -> str:
    if probability >= 0.8:
        return "Critical"
    elif probability >= 0.5:
        return "High"
    elif probability >= 0.2:
        return "Medium"
    else:
        return "Low"


def predict_transaction(transaction: dict) -> dict:
    """Score a single transaction dict, e.g.:

        {"Time": 40000, "V1": -1.2, ..., "V28": 0.05, "Amount": 129.99}

    Returns a dict with fraud_probability, risk_level, and recommended_action.
    Missing V-columns are filled with 0.0; missing Amount defaults to 0.0.
    """
    if "Amount" not in transaction:
        raise ValueError("Transaction is missing required field 'Amount'.")

    model, scaler = _load_artifacts()

    expected_columns = list(getattr(model, "feature_names_in_", []))
    if not expected_columns:
        raise RuntimeError(
            "Model has no feature_names_in_; retrain with a pandas DataFrame "
            "(not a raw numpy array) so column names are preserved."
        )

    row = {col: transaction.get(col, 0.0) for col in expected_columns}
    df = pd.DataFrame([row], columns=expected_columns)

    if "Amount" in df.columns:
        df["Amount"] = scaler.transform(df[["Amount"]])

    probability = float(model.predict_proba(df)[:, 1][0])
    level = risk_level(probability)

    recommended_action = {
        "Critical": "Block transaction and escalate to fraud team immediately.",
        "High": "Send transaction for manual review.",
        "Medium": "Flag for monitoring; no immediate action required.",
        "Low": "No action needed.",
    }[level]

    return {
        "fraud_probability": round(probability, 4),
        "risk_level": level,
        "recommended_action": recommended_action,
    }


if __name__ == "__main__":
    # Minimal smoke test with a dummy transaction.
    dummy = {"Time": 40000, "Amount": 129.99}
    try:
        result = predict_transaction(dummy)
        print(result)
    except FileNotFoundError as e:
        print(e)
