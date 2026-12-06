# Verification results

Run date: 2026-12-06. Commands were executed from the project root with Python 3.12.

## Model and integration checks

| Check | Observed result | Status |
|---|---:|---|
| Dataset rows | 5,088 | PASS |
| Fraud labels | 59 | PASS |
| Engineered features | 7, in expected order | PASS |
| Random Forest input features | 7 | PASS |
| Scaler input features | 7 | PASS |
| Saved metrics JSON | Random Forest, Logistic Regression, feature importance, training info | PASS |
| Normal case: PKR 2,000 JazzCash | prediction=0, probability=0.0000, risk=Low | PASS |
| High case: PKR 100,000 Raast at 03:00 | prediction=1, probability=0.9101, risk=High | PASS |

## Required test cases

| ID | Case | Input | Actual observed output | Status |
|---|---|---|---|---|
| TC-01 | High-amount fraud | 100,000 PKR, Raast, 03:00 | prediction=1, risk=High, probability=0.9101 | PASS |
| TC-02 | Normal transaction | 2,000 PKR, JazzCash, 14:00 | prediction=0, risk=Low, probability=0.0000 | PASS |
| TC-03 | Invalid zero amount | 0 PKR | `ValueError` raised | PASS |
| TC-04 | Negative amount | -500 PKR | `ValueError` raised | PASS |
| TC-05 | SQLite persistence | saved normal/high records | write succeeded, timestamp present, records re-read after fresh connection | PASS |
| TC-06 | Feature consistency | same raw input through inference pipeline | 7 columns, expected order, no NaN | PASS |
| TC-07 | Stratified split | supplied dataset | train/test sizes 4,070/1,018 and fraud preserved | PASS |
| TC-08 | Full preprocessing | supplied CSV | shape 5,088 x 7, zero NaN, 59 fraud labels | PASS |
| TC-09 | Unknown method | 5,000 PKR, unknown method | valid prediction; `method_encoded=-1` | PASS |
| TC-10 | Risk thresholds | multiple real model inputs | Low/Medium/High labels match probability thresholds | PASS |
| TC-11 | Missing input | empty payment method | `ValueError` raised before inference | PASS |
| TC-12 | Extreme amount | 10,000,000 PKR, Card | bounded probability, valid prediction and risk label | PASS |

## Executed suites

- `python tests/test_fraud_detection.py`: **12 passed / 0 failed**.
- `python test_phase3.py`: **all 10 phase checks passed**.
- `python -m py_compile app.py src\\*.py`: passed.

The standalone suite originally had a Windows CP1252 console-only failure from a checkmark character; the test runner now configures UTF-8 output and completes cleanly.
