"""
predict.py
==========
Provides a single public function: predict_fraud()

This module is imported by the Streamlit app (app.py) to make predictions
on new payment inputs. It loads the saved model and scaler from disk once
(cached) and uses them for every prediction.

Risk levels are determined by the model's raw probability output:
  - Low    : prob < 0.30
  - Medium : 0.30 <= prob < 0.60
  - High   : prob >= 0.60

These thresholds are intentionally conservative — in fraud detection,
it is better to surface potential fraud for review than to miss it.
"""

import os
import joblib
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import build_single_input


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH  = os.path.join(MODELS_DIR, "fraud_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")


# ---------------------------------------------------------------------------
# Lazy model loader (loads once per session)
# ---------------------------------------------------------------------------

_rf_model = None
_scaler   = None


def _load_model():
    """Load model and scaler from disk on first call. Reuse on subsequent calls."""
    global _rf_model, _scaler

    if _rf_model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. "
                "Please run: python src/train_model.py"
            )
        if not os.path.exists(SCALER_PATH):
            raise FileNotFoundError(
                f"Scaler not found at {SCALER_PATH}. "
                "Please run: python src/train_model.py"
            )
        _rf_model = joblib.load(MODEL_PATH)
        _scaler   = joblib.load(SCALER_PATH)

        # Streamlit runs the model inside an interactive web process.  Some
        # training environments persist Random Forest with n_jobs=-1, which
        # can fail on locked-down Windows machines when it tries to spawn
        # worker processes.  A single worker is reliable for this one-row
        # prediction path and keeps the app responsive.
        if hasattr(_rf_model, "n_jobs"):
            _rf_model.set_params(n_jobs=1)

    return _rf_model, _scaler


# ---------------------------------------------------------------------------
# Risk level helper
# ---------------------------------------------------------------------------

def _get_risk_level(prob: float) -> str:
    """Convert a fraud probability into a human-readable risk level."""
    if prob >= 0.60:
        return "High"
    elif prob >= 0.30:
        return "Medium"
    else:
        return "Low"


# ---------------------------------------------------------------------------
# Main prediction function
# ---------------------------------------------------------------------------

def predict_fraud(amount_pkr: float, method: str, paid_at) -> dict:
    """
    Predict whether a payment is fraudulent.

    Parameters
    ----------
    amount_pkr : float
        Payment amount in Pakistani Rupees. Must be > 0.
    method : str
        Payment method. Must be one of:
        Card, Cash on Service, Easypaisa, JazzCash, Raast, Sahulat Wallet
    paid_at : str or datetime
        Timestamp of the payment (e.g. "2026-06-15 14:30:00").

    Returns
    -------
    dict with keys:
        fraud_probability : float  — model's probability of fraud (0.0–1.0)
        prediction        : int    — 1 = fraud, 0 = normal
        risk_level        : str    — "Low", "Medium", or "High"
        features_used     : dict   — the engineered features sent to the model
    """

    # Input validation
    if amount_pkr <= 0:
        raise ValueError("Payment amount must be greater than zero.")
    if not method or not isinstance(method, str):
        raise ValueError("Payment method must be a non-empty string.")

    # Build feature row
    feature_row = build_single_input(amount_pkr, method, paid_at)

    # Load model (cached after first call)
    model, scaler = _load_model()

    # Scale features
    row_scaled = scaler.transform(feature_row)

    # Predict
    prob = float(model.predict_proba(row_scaled)[0][1])
    pred = int(model.predict(row_scaled)[0])
    risk = _get_risk_level(prob)

    return {
        "fraud_probability": round(prob, 4),
        "prediction":        pred,
        "risk_level":        risk,
        "features_used":     feature_row.iloc[0].to_dict(),
    }


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_inputs = [
        (100_000, "Raast",          "2026-01-15 03:00:00"),
        (2_000,   "JazzCash",       "2026-06-10 14:00:00"),
        (50_000,  "Card",           "2026-03-20 02:30:00"),
        (1_200,   "Easypaisa",      "2026-08-01 10:15:00"),
    ]

    print("Testing predict.py...\n")
    for amount, method, ts in test_inputs:
        result = predict_fraud(amount, method, ts)
        print(f"Amount: {amount:>8,} PKR | Method: {method:<18} | "
              f"Prob: {result['fraud_probability']:.4f} | "
              f"Risk: {result['risk_level']}")
    print("\npredict.py sanity check PASSED.")
