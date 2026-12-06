"""
tests/test_fraud_detection.py
==============================
Documented test cases for Sahulat AI — Intelligent Payment Fraud Detection System.
Hackathon: Saylani FemHack 2026

Covers:
  TC-01  High-amount transaction flagged as fraud
  TC-02  Low-amount normal transaction
  TC-03  Zero amount raises ValueError
  TC-04  Negative amount raises ValueError
  TC-05  SQLite write and read back
  TC-06  Feature engineering consistency
  TC-07  Stratified split preserves fraud ratio
  TC-08  Preprocessing column order and no NaN
  TC-09  Unknown payment method handled without crash
  TC-10  Risk level thresholds are correct

Run with:
    py -3.12 -m pytest tests/test_fraud_detection.py -v
or:
    py -3.12 tests/test_fraud_detection.py
"""

import sys
import os
import sqlite3
import tempfile
import shutil

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

# Make sure the project root is on the path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import numpy as np
from src.preprocess import (
    load_data, build_features_and_labels, build_single_input,
    engineer_features, FEATURE_COLUMNS, PAYMENT_METHODS
)
from src.predict import predict_fraud
from src.database import init_db, save_prediction, get_all_predictions, get_prediction_count
from sklearn.model_selection import train_test_split


# ===========================================================================
# Test helpers
# ===========================================================================

def _run(name, fn):
    """Run a single test and report PASS / FAIL."""
    try:
        fn()
        print(f"  [PASS]  {name}")
        return True
    except AssertionError as e:
        print(f"  [FAIL]  {name}")
        print(f"          AssertionError: {e}")
        return False
    except Exception as e:
        print(f"  [FAIL]  {name}")
        print(f"          {type(e).__name__}: {e}")
        return False


# ===========================================================================
# TC-01 — High-amount transaction flagged as fraud
# ===========================================================================
def tc01_high_amount_fraud():
    """
    Given a very high-amount payment (PKR 100,000) via Raast at 3 am,
    the model should flag it as High risk / prediction=1.

    Why: EDA showed fraud transactions average PKR 22,338 vs PKR 4,670 for normal.
    PKR 100,000 is well above the is_high_amount threshold of 20,000.
    Raast has the highest fraud rate (1.56%) in the dataset.
    """
    result = predict_fraud(100_000.0, "Raast", "2026-01-15 03:00:00")

    assert "fraud_probability" in result, "fraud_probability key missing"
    assert "risk_level"        in result, "risk_level key missing"
    assert "prediction"        in result, "prediction key missing"
    assert "features_used"     in result, "features_used key missing"

    assert result["prediction"] == 1, (
        f"Expected prediction=1 (Fraud), got {result['prediction']}"
    )
    assert result["risk_level"] == "High", (
        f"Expected risk_level=High, got {result['risk_level']}"
    )
    assert result["fraud_probability"] > 0.5, (
        f"Expected fraud_probability > 0.5, got {result['fraud_probability']:.4f}"
    )
    assert 0.0 <= result["fraud_probability"] <= 1.0, "Probability out of [0,1]"


# ===========================================================================
# TC-02 — Low-amount normal transaction
# ===========================================================================
def tc02_low_amount_normal():
    """
    Given a low-amount payment (PKR 2,000) via JazzCash at 2 pm,
    the model should classify it as Low risk / prediction=0.

    Why: PKR 2,000 is below the dataset average of PKR 4,670.
    JazzCash has a moderate fraud rate (1.07%) and 2 pm is a busy daytime hour.
    """
    result = predict_fraud(2_000.0, "JazzCash", "2026-06-10 14:00:00")

    assert result["prediction"] == 0, (
        f"Expected prediction=0 (Normal), got {result['prediction']}"
    )
    assert result["risk_level"] == "Low", (
        f"Expected risk_level=Low, got {result['risk_level']}"
    )
    assert result["fraud_probability"] < 0.3, (
        f"Expected fraud_probability < 0.3, got {result['fraud_probability']:.4f}"
    )
    assert 0.0 <= result["fraud_probability"] <= 1.0


# ===========================================================================
# TC-03 — Zero amount raises ValueError
# ===========================================================================
def tc03_zero_amount_raises():
    """
    A payment of PKR 0 is invalid and must raise ValueError.

    Why: Zero-amount transactions cannot occur in a real payment system.
    The validation guard in predict.py must catch this before the model runs.
    """
    raised = False
    try:
        predict_fraud(0.0, "Card", "2026-01-01 10:00:00")
    except ValueError:
        raised = True

    assert raised, "Expected ValueError for amount=0 but no exception was raised"


# ===========================================================================
# TC-04 — Negative amount raises ValueError
# ===========================================================================
def tc04_negative_amount_raises():
    """
    A negative payment amount must raise ValueError.

    Why: Negative amounts are physically impossible for a payment transaction.
    """
    raised = False
    try:
        predict_fraud(-500.0, "Easypaisa", "2026-01-01 10:00:00")
    except ValueError:
        raised = True

    assert raised, "Expected ValueError for amount=-500 but no exception was raised"


# ===========================================================================
# TC-05 — SQLite write and read back
# ===========================================================================
def tc05_sqlite_write_read():
    """
    After saving a prediction to the database, it must be retrievable
    with the same values.

    Why: The prediction history tab depends on this. If records are saved
    but not retrievable, the history dashboard shows stale or empty data.
    """
    # Use the real project DB (not a temp file, so the test reflects production)
    init_db()
    count_before = get_prediction_count()

    ok = save_prediction(
        amount_pkr=47_500.0,
        method="Raast",
        txn_date="2026-12-06",
        txn_time="02:15",
        fraud_prob=0.8821,
        risk_level="High",
        prediction=1,
    )
    assert ok, "save_prediction() returned False — DB write failed"

    count_after = get_prediction_count()
    assert count_after == count_before + 1, (
        f"Expected count to increase by 1: before={count_before} after={count_after}"
    )

    rows = get_all_predictions()
    assert len(rows) >= 1, "get_all_predictions() returned empty list"

    latest = rows[0]  # most recent first
    assert abs(latest["amount_pkr"] - 47_500.0) < 0.01, (
        f"Amount mismatch: {latest['amount_pkr']}"
    )
    assert latest["method"]     == "Raast",  f"Method mismatch: {latest['method']}"
    assert latest["risk_level"] == "High",   f"Risk mismatch: {latest['risk_level']}"
    assert latest["prediction"] == 1,        f"Prediction mismatch: {latest['prediction']}"
    assert abs(latest["fraud_prob"] - 0.8821) < 0.0001, (
        f"Fraud prob mismatch: {latest['fraud_prob']}"
    )


# ===========================================================================
# TC-06 — Feature engineering consistency
# ===========================================================================
def tc06_feature_engineering():
    """
    build_single_input() must produce feature values that exactly match
    what the training pipeline produces for the same raw inputs.

    Why: If inference features differ from training features (data leakage or
    mismatch), predictions will be unreliable. This test checks every column.
    """
    # Known input
    amount   = 10_000.0
    method   = "Card"
    paid_at  = "2026-06-15 14:30:00"   # Monday, hour=14, month=6

    row = build_single_input(amount, method, paid_at)

    # Shape
    assert row.shape == (1, 7), f"Expected (1,7), got {row.shape}"
    assert list(row.columns) == FEATURE_COLUMNS, (
        f"Column mismatch: {list(row.columns)}"
    )

    r = row.iloc[0]

    # Amount columns
    assert abs(r["amount_pkr"] - amount) < 1e-6
    assert abs(r["amount_log"] - float(np.log1p(amount))) < 1e-9, (
        f"amount_log mismatch: {r['amount_log']}"
    )
    assert r["is_high_amount"] == 0, (
        f"10,000 PKR should not be high_amount, got {r['is_high_amount']}"
    )

    # Time features
    assert r["hour"]        == 14, f"hour={r['hour']}"
    assert r["month"]       == 6,  f"month={r['month']}"
    assert r["day_of_week"] == 0,  f"day_of_week={r['day_of_week']} (expected 0=Monday)"

    # Method encoding — Card should encode to 0 (sorted alphabetically: Card is first)
    expected_map = {m: i for i, m in enumerate(sorted(PAYMENT_METHODS))}
    assert r["method_encoded"] == expected_map["Card"], (
        f"method_encoded={r['method_encoded']}, expected {expected_map['Card']}"
    )

    # No NaN values
    assert not row.isnull().any().any(), "NaN values found in feature row"


# ===========================================================================
# TC-07 — Stratified split preserves fraud ratio
# ===========================================================================
def tc07_stratified_split():
    """
    After an 80/20 stratified split, both train and test sets must contain
    fraud examples and the fraud rate must stay within 0.5% of the full rate.

    Why: With only 59 fraud cases, a random split could put zero fraud cases
    in the test set, making evaluation meaningless. Stratification prevents this.
    """
    df = load_data(os.path.join(BASE_DIR, "data", "payments.csv"))
    X, y = build_features_and_labels(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    full_rate  = float(y.mean())
    train_rate = float(y_train.mean())
    test_rate  = float(y_test.mean())

    assert int(y_train.sum()) > 0, "No fraud cases in training set"
    assert int(y_test.sum())  > 0, "No fraud cases in test set"
    assert abs(train_rate - full_rate) < 0.005, (
        f"Train fraud rate {train_rate:.4f} drifts too far from full rate {full_rate:.4f}"
    )
    assert abs(test_rate - full_rate) < 0.005, (
        f"Test fraud rate {test_rate:.4f} drifts too far from full rate {full_rate:.4f}"
    )
    assert len(X_train) == 4070, f"Train size={len(X_train)}"
    assert len(X_test)  == 1018, f"Test size={len(X_test)}"


# ===========================================================================
# TC-08 — Preprocessing column order and no NaN on full dataset
# ===========================================================================
def tc08_preprocessing_no_nan():
    """
    After running the full preprocessing pipeline on payments.csv:
      - The feature matrix must have exactly 7 columns in the correct order.
      - There must be zero NaN values anywhere in the matrix.
      - The label vector must have exactly 59 fraud cases.

    Why: NaN values silently break scikit-learn models at inference time.
    Column order determines which feature each model weight applies to.
    """
    df = load_data(os.path.join(BASE_DIR, "data", "payments.csv"))
    X, y = build_features_and_labels(df)

    assert list(X.columns) == FEATURE_COLUMNS, (
        f"Column order wrong: {list(X.columns)}"
    )
    assert X.shape == (5088, 7), f"Shape={X.shape}"
    assert X.isnull().sum().sum() == 0, "NaN values in feature matrix"
    assert int(y.sum()) == 59, f"Fraud count={int(y.sum())}"

    # Spot-check log transform on the first 100 rows
    log_ok = (np.abs(X["amount_log"].iloc[:100] - np.log1p(X["amount_pkr"].iloc[:100])) < 1e-9).all()
    assert log_ok, "amount_log != log1p(amount_pkr) in first 100 rows"


# ===========================================================================
# TC-09 — Unknown payment method handled without crash
# ===========================================================================
def tc09_unknown_payment_method():
    """
    If the user enters a payment method not in the training set,
    the app must not crash — it should return a valid prediction
    with method_encoded set to -1.

    Why: Real-world apps may receive unexpected input. The app should degrade
    gracefully rather than showing a Python traceback to the user.
    """
    result = predict_fraud(5_000.0, "UnknownMethod", "2026-06-01 10:00:00")

    assert "fraud_probability" in result
    assert "prediction"        in result
    assert "risk_level"        in result
    assert 0.0 <= result["fraud_probability"] <= 1.0, (
        f"Probability out of [0,1]: {result['fraud_probability']}"
    )
    assert result["prediction"] in [0, 1], (
        f"Prediction must be 0 or 1, got {result['prediction']}"
    )
    assert result["features_used"]["method_encoded"] == -1, (
        "Unknown method should produce method_encoded=-1"
    )


# ===========================================================================
# TC-10 — Risk level thresholds are correct
# ===========================================================================
def tc10_risk_thresholds():
    """
    The risk level label must match the documented thresholds:
      Low    — fraud_probability < 0.30
      Medium — 0.30 <= fraud_probability < 0.60
      High   — fraud_probability >= 0.60

    We verify this across a range of real model predictions, not mocked values.

    Why: The risk badge shown to users is derived from these thresholds.
    If the threshold logic is wrong, users see misleading risk labels.
    """
    # Collect a spread of predictions
    test_cases = [
        (500,    "Sahulat Wallet", "2026-06-01 09:00:00"),
        (2_000,  "JazzCash",       "2026-06-01 14:00:00"),
        (10_000, "Card",           "2026-06-01 11:00:00"),
        (25_000, "Raast",          "2026-06-01 02:00:00"),
        (50_000, "Card",           "2026-03-20 02:30:00"),
        (100_000,"Raast",          "2026-01-15 03:00:00"),
    ]

    for amount, method, ts in test_cases:
        result  = predict_fraud(amount, method, ts)
        p       = result["fraud_probability"]
        risk    = result["risk_level"]

        if p >= 0.60:
            expected = "High"
        elif p >= 0.30:
            expected = "Medium"
        else:
            expected = "Low"

        assert risk == expected, (
            f"Threshold mismatch: amount={amount} method={method} "
            f"prob={p:.4f} risk={risk} expected={expected}"
        )
        assert risk in {"Low", "Medium", "High"}, f"Invalid risk value: {risk}"


# ===========================================================================
# TC-11 / TC-12 — Missing and extreme input validation
# ===========================================================================
def tc11_missing_method():
    """A missing payment method must be rejected before model inference."""
    try:
        predict_fraud(1000.0, "", "2026-01-01 10:00:00")
    except ValueError:
        return
    raise AssertionError("Expected ValueError for an empty payment method")


def tc12_extreme_amount():
    """The model must return a bounded result for the UI maximum amount."""
    result = predict_fraud(10_000_000.0, "Card", "2026-01-01 10:00:00")
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["prediction"] in {0, 1}
    assert result["risk_level"] in {"Low", "Medium", "High"}


# ===========================================================================
# Runner
# ===========================================================================
def run_all():
    tests = [
        ("TC-01  High-amount transaction flagged as fraud",        tc01_high_amount_fraud),
        ("TC-02  Low-amount normal transaction",                    tc02_low_amount_normal),
        ("TC-03  Zero amount raises ValueError",                    tc03_zero_amount_raises),
        ("TC-04  Negative amount raises ValueError",                tc04_negative_amount_raises),
        ("TC-05  SQLite write and read back",                       tc05_sqlite_write_read),
        ("TC-06  Feature engineering consistency",                  tc06_feature_engineering),
        ("TC-07  Stratified split preserves fraud ratio",           tc07_stratified_split),
        ("TC-08  Preprocessing column order and no NaN",            tc08_preprocessing_no_nan),
        ("TC-09  Unknown payment method handled without crash",     tc09_unknown_payment_method),
        ("TC-10  Risk level thresholds are correct",                tc10_risk_thresholds),
        ("TC-11  Missing payment method raises ValueError",         tc11_missing_method),
        ("TC-12  Extreme amount returns bounded prediction",        tc12_extreme_amount),
    ]

    sep = "=" * 62
    print(sep)
    print("SAHULAT AI — FRAUD DETECTION TEST SUITE")
    print("Hackathon: Saylani FemHack 2026")
    print(sep)

    passed = 0
    failed = 0
    for name, fn in tests:
        ok = _run(name, fn)
        if ok:
            passed += 1
        else:
            failed += 1

    print(sep)
    print(f"Results: {passed} passed / {failed} failed / {len(tests)} total")
    if failed == 0:
        print("ALL TESTS PASSED")
    else:
        print(f"FAILED: {failed} test(s) need attention")
    print(sep)
    return failed == 0


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)
