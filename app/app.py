import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Allow running `streamlit run app/app.py` from the repo root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluate import threshold_sweep
from src.predict import predict_transaction, risk_level
from src.preprocessing import add_engineered_features

st.set_page_config(
    page_title="Credit Card Fraud Monitor",
    page_icon="💳",
    layout="wide",
)

MODEL_PATH = "models/fraud_detector.pkl"
SCALER_PATH = "models/scaler.pkl"
DATA_PATH = "data/raw/creditcard.csv"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


@st.cache_data
def load_scored_data(_model, _scaler, sample_size: int = 20000):
    """Load a sample of the dataset and score it, for dashboard-wide stats."""
    df = pd.read_csv(DATA_PATH)
    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=42)

    # Must match the feature engineering applied during training
    # (see src/preprocessing.py: prepare_dataset -> add_engineered_features)
    df = add_engineered_features(df)

    feature_cols = list(getattr(_model, "feature_names_in_", df.drop(columns=["Class"]).columns))
    X = df[feature_cols].copy()
    if "Amount" in X.columns:
        X["Amount"] = _scaler.transform(X[["Amount"]])

    df["fraud_probability"] = _model.predict_proba(X)[:, 1]
    df["risk_level"] = df["fraud_probability"].apply(risk_level)
    return df


st.title("💳 Credit Card Fraud Monitor")

if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
    st.error(
        "No trained model found. Run `python -m src.train` first to train "
        "and save a model to the `models/` directory."
    )
    st.stop()

model, scaler = load_artifacts()

tab_overview, tab_queue, tab_single = st.tabs(
    ["📊 Overview", "🔍 Investigation Queue", "🧾 Score a Transaction"]
)

with tab_overview:
    if not os.path.exists(DATA_PATH):
        st.warning(
            f"No dataset found at `{DATA_PATH}`. Add creditcard.csv there to "
            "populate dataset-wide stats. You can still use the "
            "'Score a Transaction' tab below."
        )
    else:
        df = load_scored_data(model, scaler)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Transactions analyzed", f"{len(df):,}")
        flagged = int((df["fraud_probability"] >= 0.5).sum())
        col2.metric("Transactions flagged", f"{flagged:,}")
        high_risk = int((df["risk_level"].isin(["High", "Critical"])).sum())
        col3.metric("High-risk transactions", f"{high_risk:,}")
        if "Class" in df.columns and df["Class"].sum() > 0:
            recall = (
                (df["fraud_probability"] >= 0.5) & (df["Class"] == 1)
            ).sum() / df["Class"].sum()
            col4.metric("Fraud recall (sample)", f"{recall:.1%}")
        else:
            col4.metric("Fraud recall (sample)", "n/a")

        st.subheader("Fraud probability distribution")
        st.bar_chart(
            np.histogram(df["fraud_probability"], bins=20)[0],
        )

        st.subheader("Transaction amount distribution")
        st.bar_chart(df["Amount"])

        if "Class" in df.columns:
            st.subheader("Precision / recall across thresholds")
            probs = df["fraud_probability"].values
            y = df["Class"].values
            sweep = threshold_sweep(y, probs)
            st.line_chart(sweep.set_index("threshold")[["precision", "recall", "f1"]])

with tab_queue:
    if not os.path.exists(DATA_PATH):
        st.info("Add a dataset to populate the investigation queue.")
    else:
        df = load_scored_data(model, scaler)
        top_n = st.slider("Number of transactions to show", 5, 100, 20)
        queue = (
            df.sort_values("fraud_probability", ascending=False)
            .head(top_n)[["Amount", "fraud_probability", "risk_level"]]
            .reset_index(drop=True)
        )
        queue["fraud_probability"] = queue["fraud_probability"].map("{:.1%}".format)
        st.dataframe(queue, use_container_width=True)

with tab_single:
    st.write("Enter transaction details to get a fraud risk score.")

    amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0, step=1.0)
    time_of_day = st.slider("Seconds since first transaction in dataset", 0, 172800, 40000)

    with st.expander("Advanced: set anonymized PCA features (V1-V28)"):
        v_values = {}
        cols = st.columns(4)
        for i in range(1, 29):
            with cols[(i - 1) % 4]:
                v_values[f"V{i}"] = st.number_input(f"V{i}", value=0.0, key=f"v_{i}")

    if st.button("Analyze Transaction", type="primary"):
        transaction = {"Time": time_of_day, "Amount": amount, **v_values}
        result = predict_transaction(transaction)

        prob = result["fraud_probability"]
        level = result["risk_level"]

        color = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}[level]

        st.subheader(f"{color} Fraud Probability: {prob:.1%}")
        st.progress(min(prob, 1.0))
        st.write(f"**Risk Level:** {level}")
        st.write(f"**Recommendation:** {result['recommended_action']}")

