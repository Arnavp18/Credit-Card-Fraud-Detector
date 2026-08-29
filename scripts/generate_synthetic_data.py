"""
scripts/generate_synthetic_data.py

Generates a small SYNTHETIC dataset that mimics the shape of the real
"Credit Card Fraud Detection" Kaggle dataset (Time, V1-V28, Amount, Class),
so you can exercise the full pipeline (train -> evaluate -> app -> API)
before downloading the real data.

This is for testing the pipeline only. Do NOT use results on synthetic
data as real fraud-detection performance numbers in your README --
always retrain on the actual Kaggle dataset for real metrics.

Usage:
    python scripts/generate_synthetic_data.py --rows 50000 --fraud-rate 0.002
"""

import argparse
import os

import numpy as np
import pandas as pd


def generate(rows: int = 50000, fraud_rate: float = 0.002, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    n_fraud = max(1, int(rows * fraud_rate))
    n_normal = rows - n_fraud

    time = rng.integers(0, 172800, size=rows).astype(float)  # 48 hours of seconds

    # Normal transactions: PCA-like features centered near 0, modest amounts
    normal_v = rng.normal(loc=0.0, scale=1.0, size=(n_normal, 28))
    normal_amount = rng.gamma(shape=2.0, scale=40.0, size=n_normal)

    # Fraudulent transactions: shifted distribution + occasional large amounts
    fraud_v = rng.normal(loc=1.5, scale=2.5, size=(n_fraud, 28))
    fraud_amount = rng.gamma(shape=2.0, scale=120.0, size=n_fraud)

    v_columns = [f"V{i}" for i in range(1, 29)]

    normal_df = pd.DataFrame(normal_v, columns=v_columns)
    normal_df["Amount"] = normal_amount
    normal_df["Class"] = 0

    fraud_df = pd.DataFrame(fraud_v, columns=v_columns)
    fraud_df["Amount"] = fraud_amount
    fraud_df["Class"] = 1

    df = pd.concat([normal_df, fraud_df], ignore_index=True)
    df["Time"] = time
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle

    column_order = ["Time"] + v_columns + ["Amount", "Class"]
    return df[column_order]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic fraud dataset for testing")
    parser.add_argument("--rows", type=int, default=50000)
    parser.add_argument("--fraud-rate", type=float, default=0.002)
    parser.add_argument("--out", default="data/raw/creditcard.csv")
    args = parser.parse_args()

    df = generate(rows=args.rows, fraud_rate=args.fraud_rate)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Wrote {len(df):,} synthetic rows to {args.out}")
    print(f"Fraud rate: {df['Class'].mean():.4%}")
