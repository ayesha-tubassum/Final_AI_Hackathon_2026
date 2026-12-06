"""
train_model.py
==============
Trains two models on the payments dataset:
  1. Random Forest  (primary model — handles class imbalance via class_weight)
  2. Logistic Regression (baseline model for comparison)

Steps performed:
  - Load and engineer features from payments.csv
  - Stratified 80/20 train-test split (preserves 1.16% fraud ratio in both sets)
  - Scale numeric features with StandardScaler
  - Train Random Forest with class_weight='balanced'
  - Train Logistic Regression with class_weight='balanced'
  - Evaluate both using PR-AUC, Precision, Recall, F1-score, Confusion Matrix
  - Save trained models + scaler to models/ directory

Run this script directly to train:
    python src/train_model.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

# Import our own preprocessing module
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import load_data, build_features_and_labels, FEATURE_COLUMNS


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "data", "payments.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_RF_PATH = os.path.join(MODELS_DIR, "fraud_model.pkl")
MODEL_LR_PATH = os.path.join(MODELS_DIR, "baseline_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")


# ---------------------------------------------------------------------------
# Training function
# ---------------------------------------------------------------------------

def train_and_evaluate():
    """
    Full training pipeline. Returns a dict of evaluation metrics.
    """

    # ------------------------------------------------------------------
    # 1. Load data and engineer features
    # ------------------------------------------------------------------
    print("=" * 60)
    print("SAHULAT AI — MODEL TRAINING")
    print("=" * 60)

    print("\n[1/6] Loading dataset...")
    df = load_data(CSV_PATH)
    X, y = build_features_and_labels(df)

    total = len(y)
    fraud_count = int(y.sum())
    normal_count = int(total - fraud_count)
    fraud_pct = fraud_count / total * 100

    print(f"  Total samples  : {total}")
    print(f"  Fraud (1)      : {fraud_count}  ({fraud_pct:.2f}%)")
    print(f"  Normal (0)     : {normal_count}  ({100 - fraud_pct:.2f}%)")
    print(f"  Feature columns: {FEATURE_COLUMNS}")

    # ------------------------------------------------------------------
    # 2. Stratified train-test split
    # ------------------------------------------------------------------
    print("\n[2/6] Stratified 80/20 train-test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y          # <-- ensures fraud ratio preserved in both splits
    )

    train_fraud = int(y_train.sum())
    test_fraud = int(y_test.sum())
    print(f"  Train size: {len(X_train)} (fraud: {train_fraud})")
    print(f"  Test size : {len(X_test)} (fraud: {test_fraud})")

    # ------------------------------------------------------------------
    # 3. Feature scaling
    # ------------------------------------------------------------------
    print("\n[3/6] Scaling features with StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit on train only
    X_test_scaled  = scaler.transform(X_test)        # transform test (no data leakage)

    joblib.dump(scaler, SCALER_PATH)
    print(f"  Scaler saved → {SCALER_PATH}")

    # ------------------------------------------------------------------
    # 4. Train Random Forest (primary model)
    # ------------------------------------------------------------------
    print("\n[4/6] Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=200,           # 200 decision trees
        max_depth=10,               # limit tree depth to prevent overfitting
        min_samples_leaf=2,
        class_weight="balanced",    # internally reweights to handle 1.16% fraud
        random_state=42,
        n_jobs=-1,                  # use all CPU cores
    )
    rf_model.fit(X_train_scaled, y_train)
    joblib.dump(rf_model, MODEL_RF_PATH)
    print(f"  Random Forest saved → {MODEL_RF_PATH}")

    # ------------------------------------------------------------------
    # 5. Train Logistic Regression (baseline)
    # ------------------------------------------------------------------
    print("\n[5/6] Training Logistic Regression (baseline)...")
    lr_model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        solver="lbfgs",
    )
    lr_model.fit(X_train_scaled, y_train)
    joblib.dump(lr_model, MODEL_LR_PATH)
    print(f"  Logistic Regression saved → {MODEL_LR_PATH}")

    # ------------------------------------------------------------------
    # 6. Evaluate both models on the test set
    # ------------------------------------------------------------------
    print("\n[6/6] Evaluating models on test set...\n")

    metrics = {}

    for name, model in [("Random Forest", rf_model), ("Logistic Regression", lr_model)]:
        y_pred      = model.predict(X_test_scaled)
        y_proba     = model.predict_proba(X_test_scaled)[:, 1]

        pr_auc      = average_precision_score(y_test, y_proba)
        f1          = f1_score(y_test, y_pred, zero_division=0)
        precision   = precision_score(y_test, y_pred, zero_division=0)
        recall      = recall_score(y_test, y_pred, zero_division=0)
        cm          = confusion_matrix(y_test, y_pred)
        report      = classification_report(y_test, y_pred, target_names=["Normal", "Fraud"])

        print(f"{'─'*50}")
        print(f"  Model     : {name}")
        print(f"  PR-AUC    : {pr_auc:.4f}")
        print(f"  F1-Score  : {f1:.4f}")
        print(f"  Precision : {precision:.4f}")
        print(f"  Recall    : {recall:.4f}")
        print(f"\n  Confusion Matrix:")
        print(f"    TN={cm[0,0]}  FP={cm[0,1]}")
        print(f"    FN={cm[1,0]}  TP={cm[1,1]}")
        print(f"\n  Classification Report:\n{report}")

        # Store precision-recall curve points for the dashboard
        prec_curve, rec_curve, thresholds = precision_recall_curve(y_test, y_proba)

        metrics[name] = {
            "pr_auc":          round(float(pr_auc), 4),
            "f1_score":        round(float(f1), 4),
            "precision":       round(float(precision), 4),
            "recall":          round(float(recall), 4),
            "confusion_matrix": cm.tolist(),
            "pr_curve": {
                "precision": prec_curve.tolist(),
                "recall":    rec_curve.tolist(),
            },
        }

    # Feature importance (Random Forest only)
    feature_importance = dict(zip(
        FEATURE_COLUMNS,
        rf_model.feature_importances_.tolist()
    ))
    metrics["feature_importance"] = feature_importance

    # Training metadata
    metrics["training_info"] = {
        "total_samples":    total,
        "train_samples":    len(X_train),
        "test_samples":     len(X_test),
        "fraud_in_train":   train_fraud,
        "fraud_in_test":    test_fraud,
        "fraud_pct":        round(fraud_pct, 4),
        "features":         FEATURE_COLUMNS,
        "primary_model":    "Random Forest",
        "baseline_model":   "Logistic Regression",
    }

    # Save metrics to JSON (the Streamlit dashboard reads this)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved → {METRICS_PATH}")
    print("\nTraining complete.")
    print("=" * 60)

    return metrics


# ---------------------------------------------------------------------------
# Verify saved model can load and predict
# ---------------------------------------------------------------------------

def verify_saved_model():
    """
    Load the saved model + scaler from disk and run a quick prediction.
    This confirms the files are not corrupted and inference works end-to-end.
    """
    print("\n--- Verifying saved model ---")

    rf = joblib.load(MODEL_RF_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Import build_single_input here to avoid circular dependency issues
    from src.preprocess import build_single_input

    test_cases = [
        (100_000, "Raast",         "2026-01-15 03:00:00"),   # very high amount, early morning
        (2_000,   "JazzCash",      "2026-06-10 14:00:00"),   # normal low amount, afternoon
        (50_000,  "Card",          "2026-03-20 02:30:00"),   # high amount, middle of night
        (1_500,   "Sahulat Wallet","2026-09-05 11:00:00"),   # low amount, daytime
    ]

    print(f"  {'Amount':>10}  {'Method':<18}  {'Fraud Prob':>10}  {'Prediction':>12}")
    print("  " + "-" * 60)
    for amount, method, timestamp in test_cases:
        row = build_single_input(amount, method, timestamp)
        row_scaled = scaler.transform(row)
        prob = rf.predict_proba(row_scaled)[0][1]
        pred = "FRAUD" if prob >= 0.5 else "Normal"
        print(f"  {amount:>10,}  {method:<18}  {prob:>10.4f}  {pred:>12}")

    print("\nModel verification PASSED.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    metrics = train_and_evaluate()
    verify_saved_model()
