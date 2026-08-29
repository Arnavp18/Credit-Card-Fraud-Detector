"""
api/main.py

FastAPI service that exposes the trained fraud model over HTTP.

Run with:
    uvicorn api.main:app --reload

Example request:
    curl -X POST http://localhost:8000/predict \
        -H "Content-Type: application/json" \
        -d '{"Amount": 829.50, "Time": 40000, "V1": -1.23, "V2": 0.73}'
"""

import os
import sys
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.predict import predict_transaction

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Scores a transaction and returns a fraud probability, risk level, and recommended action.",
    version="1.0.0",
)


class Transaction(BaseModel):
    model_config = ConfigDict(extra="allow")  # allow arbitrary V1..V28 fields

    Amount: float
    Time: Optional[float] = 0.0


class PredictionResponse(BaseModel):
    fraud_probability: float
    risk_level: str
    recommended_action: str


@app.get("/")
def read_root():
    return {"status": "ok", "message": "Credit Card Fraud Detection API is running."}


@app.get("/health")
def health_check():
    model_exists = os.path.exists("models/fraud_detector.pkl")
    return {"status": "ok" if model_exists else "model_missing"}


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    try:
        result = predict_transaction(transaction.model_dump())
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")
