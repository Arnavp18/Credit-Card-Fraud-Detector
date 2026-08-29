"""
preprocessing.py

Utilities for loading, splitting, scaling, and resampling the credit card
fraud dataset. Keeping this logic in one place ensures training and
inference always apply identical transformations.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def load_data(path: str = "data/raw/creditcard.csv") -> pd.DataFrame:
    """Load the raw transaction dataset from disk.

    Expects columns: Time, V1..V28, Amount, Class
    (this matches the standard Kaggle "Credit Card Fraud Detection" dataset).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find dataset at '{path}'. "
            "Download 'Credit Card Fraud Detection' from Kaggle and place "
            "creditcard.csv in data/raw/."
        )
    df = pd.read_csv(path)
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a few simple engineered features on top of the raw columns."""
    df = df.copy()

    if "Time" in df.columns:
        df["Hour"] = (df["Time"] / 3600) % 24

    if "Amount" in df.columns:
        df["LogAmount"] = np.log1p(df["Amount"])
        df["HighAmount"] = (df["Amount"] > df["Amount"].quantile(0.95)).astype(int)

    return df


def split_data(df: pd.DataFrame, target_col: str = "Class", test_size: float = 0.2):
    """Stratified train/test split so the fraud ratio is preserved in both sets."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def scale_amount(X_train: pd.DataFrame, X_test: pd.DataFrame, column: str = "Amount"):
    """Fit a StandardScaler on the training data only, then apply to both sets.

    Fitting on the full dataset before splitting would leak test-set
    statistics into training (data leakage), so the scaler must be fit
    strictly on X_train.
    """
    scaler = StandardScaler()

    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[column] = scaler.fit_transform(X_train[[column]])
    X_test[column] = scaler.transform(X_test[[column]])

    return X_train, X_test, scaler


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series):
    """Oversample the minority (fraud) class using SMOTE.

    IMPORTANT: only ever call this on the training split. Applying SMOTE
    before train/test splitting lets synthetic samples leak into the test
    set and will make evaluation metrics dishonestly optimistic.
    """
    from imblearn.over_sampling import SMOTE

    smote = SMOTE(random_state=RANDOM_STATE)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled


def save_scaler(scaler: StandardScaler, path: str = "models/scaler.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: str = "models/scaler.pkl") -> StandardScaler:
    return joblib.load(path)


def prepare_dataset(
    path: str = "data/raw/creditcard.csv",
    engineer_features: bool = True,
    test_size: float = 0.2,
):
    """End-to-end convenience function: load -> (optional feature engineering)
    -> split -> scale. Returns train/test splits plus the fitted scaler.
    """
    df = load_data(path)

    if engineer_features:
        df = add_engineered_features(df)

    X_train, X_test, y_train, y_test = split_data(df, test_size=test_size)
    X_train, X_test, scaler = scale_amount(X_train, X_test)

    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler = prepare_dataset()
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Train fraud rate: {y_train.mean():.4%}")
    print(f"Test fraud rate:  {y_test.mean():.4%}")
