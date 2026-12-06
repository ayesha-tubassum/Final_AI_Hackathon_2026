"""
preprocess.py
=============
Responsible for:
  1. Loading payments.csv from disk.
  2. Parsing datetime column and extracting time-based features.
  3. Encoding the categorical 'method' column.
  4. Building the final feature matrix (X) and label vector (y).

IMPORTANT:
  - 'is_flagged_fraud' is NEVER included as an input feature (it is the label).
  - 'payment_id' and 'booking_id' are unique IDs — not predictive. They are dropped.
  - 'paid_at' is used only to extract numeric features (hour, day_of_week, month).
"""

import pandas as pd
import numpy as np
import os


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# The 6 payment methods seen in the dataset.
# We define them here so the encoder is consistent between training and inference.
PAYMENT_METHODS = [
    "Card",
    "Cash on Service",
    "Easypaisa",
    "JazzCash",
    "Raast",
    "Sahulat Wallet",
]

# Feature names in the exact order the model expects them.
# If you change this list, retrain the model.
FEATURE_COLUMNS = [
    "amount_pkr",
    "amount_log",
    "is_high_amount",
    "hour",
    "day_of_week",
    "month",
    "method_encoded",
]


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_data(csv_path: str) -> pd.DataFrame:
    """
    Load the payments CSV file and perform basic validation.

    Parameters
    ----------
    csv_path : str
        Path to the payments.csv file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with all original columns.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist at the given path.
    ValueError
        If required columns are missing.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = {
        "payment_id", "booking_id", "method",
        "amount_pkr", "paid_at", "is_flagged_fraud"
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Parse datetime
    df["paid_at"] = pd.to_datetime(df["paid_at"])

    return df


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the engineered features used by the ML model.

    New columns added:
      - amount_log     : log1p(amount_pkr) to reduce right skew
      - is_high_amount : 1 if amount_pkr > 20000 (heuristic from EDA)
      - hour           : hour of day extracted from paid_at (0–23)
      - day_of_week    : day of week (0=Monday … 6=Sunday)
      - month          : month of year (1–12)
      - method_encoded : integer code for payment method (sorted alphabetically)

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with at least 'amount_pkr', 'paid_at', 'method' columns.

    Returns
    -------
    pd.DataFrame
        Original dataframe with the new columns appended.
    """
    df = df.copy()

    # Numeric transformations
    df["amount_log"] = np.log1p(df["amount_pkr"])
    df["is_high_amount"] = (df["amount_pkr"] > 20_000).astype(int)

    # Time-based features (no data leakage — these come from the timestamp)
    df["hour"] = df["paid_at"].dt.hour
    df["day_of_week"] = df["paid_at"].dt.day_of_week
    df["month"] = df["paid_at"].dt.month

    # Encode payment method as an integer
    # We use a fixed sorted list so the mapping never changes between runs.
    method_map = {m: i for i, m in enumerate(sorted(PAYMENT_METHODS))}
    df["method_encoded"] = df["method"].map(method_map)

    # If an unseen method appears, fill with -1 (edge case for inference)
    df["method_encoded"] = df["method_encoded"].fillna(-1).astype(int)

    return df


# ---------------------------------------------------------------------------
# Build X and y
# ---------------------------------------------------------------------------

def build_features_and_labels(df: pd.DataFrame):
    """
    Extract the feature matrix X and label vector y from the engineered dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe that already has engineered features (run engineer_features first).

    Returns
    -------
    X : pd.DataFrame
        Feature matrix with columns defined in FEATURE_COLUMNS.
    y : pd.Series
        Binary label: 1 = fraud, 0 = normal.
    """
    df = engineer_features(df)

    X = df[FEATURE_COLUMNS].copy()
    y = df["is_flagged_fraud"].astype(int)

    return X, y


# ---------------------------------------------------------------------------
# Single-row feature builder (used during inference / prediction)
# ---------------------------------------------------------------------------

def build_single_input(amount_pkr: float, method: str, paid_at) -> pd.DataFrame:
    """
    Build a single-row feature dataframe from raw user input.
    Used by the Streamlit app when making predictions on new payments.

    Parameters
    ----------
    amount_pkr : float
        Payment amount in PKR.
    method : str
        Payment method (must be one of PAYMENT_METHODS).
    paid_at : datetime-like
        Timestamp of the payment.

    Returns
    -------
    pd.DataFrame
        One-row dataframe with FEATURE_COLUMNS as columns.
    """
    paid_at = pd.to_datetime(paid_at)

    method_map = {m: i for i, m in enumerate(sorted(PAYMENT_METHODS))}
    method_encoded = method_map.get(method, -1)

    row = {
        "amount_pkr": float(amount_pkr),
        "amount_log": float(np.log1p(amount_pkr)),
        "is_high_amount": int(amount_pkr > 20_000),
        "hour": int(paid_at.hour),
        "day_of_week": int(paid_at.day_of_week),
        "month": int(paid_at.month),
        "method_encoded": method_encoded,
    }

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# Quick sanity check (run this file directly to test)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "payments.csv")

    print("Loading dataset...")
    df = load_data(csv_path)
    print(f"  Rows: {len(df)}, Columns: {list(df.columns)}")

    print("\nEngineering features...")
    X, y = build_features_and_labels(df)
    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Label distribution:\n{y.value_counts()}")
    print(f"\n  Feature sample:\n{X.head(3)}")

    print("\nBuilding single inference row...")
    row = build_single_input(50000, "Raast", "2026-06-15 03:30:00")
    print(row)
    print("\npreprocess.py sanity check PASSED.")
