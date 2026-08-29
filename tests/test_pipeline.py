"""
tests/test_pipeline.py

Basic tests for the preprocessing, evaluation, and prediction pipeline.
Run with:
    pytest

Tests that require a trained model / dataset are skipped automatically
if the relevant artifacts aren't present (e.g. in a fresh clone before
running `python -m src.train`).
"""

import os

import numpy as np
import pandas as pd
import pytest

from src.evaluate import cost_based_threshold, threshold_sweep
from src.predict import risk_level

MODEL_PATH = "models/fraud_detector.pkl"
SCALER_PATH = "models/scaler.pkl"
DATA_PATH = "data/raw/creditcard.csv"

model_available = os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)
data_available = os.path.exists(DATA_PATH)


def test_risk_level_boundaries():
    assert risk_level(0.95) == "Critical"
    assert risk_level(0.8) == "Critical"
    assert risk_level(0.6) == "High"
    assert risk_level(0.5) == "High"
    assert risk_level(0.3) == "Medium"
    assert risk_level(0.2) == "Medium"
    assert risk_level(0.05) == "Low"


def test_threshold_sweep_shape_and_bounds():
    y = np.array([0, 0, 1, 0, 1, 0, 0, 1])
    probs = np.array([0.1, 0.2, 0.9, 0.05, 0.6, 0.3, 0.4, 0.8])

    result = threshold_sweep(y, probs, thresholds=[0.3, 0.5, 0.7])

    assert len(result) == 3
    assert set(["threshold", "precision", "recall", "f1"]).issubset(result.columns)
    assert (result["precision"] >= 0).all() and (result["precision"] <= 1).all()
    assert (result["recall"] >= 0).all() and (result["recall"] <= 1).all()


def test_cost_based_threshold_sorts_by_lowest_cost():
    y = np.array([0, 0, 1, 0, 1, 0, 0, 1])
    probs = np.array([0.1, 0.2, 0.9, 0.05, 0.6, 0.3, 0.4, 0.8])

    result = cost_based_threshold(
        y, probs, cost_false_negative=500, cost_false_positive=10,
        thresholds=[0.3, 0.5, 0.7],
    )

    costs = result["estimated_cost"].tolist()
    assert costs == sorted(costs)


@pytest.mark.skipif(not model_available, reason="No trained model found; run `python -m src.train` first.")
def test_predict_transaction_returns_valid_probability():
    from src.predict import predict_transaction

    dummy = {"Time": 40000, "Amount": 129.99}
    result = predict_transaction(dummy)

    assert "fraud_probability" in result
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["risk_level"] in {"Low", "Medium", "High", "Critical"}


@pytest.mark.skipif(not model_available, reason="No trained model found; run `python -m src.train` first.")
def test_predict_transaction_missing_amount_raises():
    from src.predict import predict_transaction

    with pytest.raises(Exception):
        predict_transaction({"Time": 40000})  # missing required 'Amount'


@pytest.mark.skipif(not data_available, reason="No dataset found; add data/raw/creditcard.csv.")
def test_dataset_has_expected_columns():
    df = pd.read_csv(DATA_PATH, nrows=5)
    for col in ["Time", "Amount", "Class"]:
        assert col in df.columns
