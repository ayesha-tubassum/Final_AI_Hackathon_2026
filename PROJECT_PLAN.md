# Sahulat AI – Intelligent Payment Fraud Detection System
## Project Plan & Architecture Document

**Hackathon:** Saylani FemHack 2026  
**Team:** Individual Participant  
**Date:** December 2026

---

## 1. Dataset Analysis Summary

### File: `data/payments.csv`

| Property | Value |
|---|---|
| Total Records | 5,088 |
| Columns | 6 |
| Duplicate IDs | 0 |
| Missing Values | None |
| Date Range | Jan 2025 – Dec 2026 |

### Columns

| Column | Type | Description |
|---|---|---|
| `payment_id` | String | Unique transaction ID (e.g. T000002) |
| `booking_id` | String | Associated booking ID |
| `method` | String (categorical) | Payment method used |
| `amount_pkr` | Integer | Payment amount in Pakistani Rupees |
| `paid_at` | DateTime | Timestamp of the payment |
| `is_flagged_fraud` | Binary (0/1) | **Target variable** – 1 = fraud |

### Fraud Distribution

| Class | Count | Percentage |
|---|---|---|
| Normal (0) | 5,029 | 98.84% |
| Fraud (1) | 59 | 1.16% |

> **Key insight:** The dataset is severely imbalanced. Only 59 of 5,088 transactions are fraud. This requires stratified splitting and SMOTE/class-weight handling.

### Payment Methods

| Method | Total | Fraud | Fraud Rate |
|---|---|---|---|
| Card | 862 | 8 | 0.93% |
| JazzCash | 843 | 9 | 1.07% |
| Cash on Service | 839 | 11 | 1.31% |
| Easypaisa | 877 | 11 | 1.25% |
| Sahulat Wallet | 832 | 7 | 0.84% |
| Raast | 835 | 13 | 1.56% |

### Key Statistical Findings

- **Avg amount for fraud transactions:** PKR 22,338 (nearly 5× higher than normal)
- **Avg amount for normal transactions:** PKR 4,670
- **Max fraud amount:** PKR 113,550
- **Min fraud amount:** PKR 1,350
- **Fraud hours:** Spread across all 24 hours — no single overnight spike
- **Raast** has the highest fraud rate (1.56%); **Sahulat Wallet** has the lowest (0.84%)

### Features We Will Engineer for the Model

We will NOT use `is_flagged_fraud` as an input (it is the label). We will NOT use `payment_id` or `booking_id` (they are unique identifiers, not predictive signals). We will derive the following features from the remaining columns:

| Feature | Source | Reasoning |
|---|---|---|
| `amount_pkr` | Direct | Fraud txns avg 5× higher amount |
| `method_encoded` | Label encode `method` | Different methods have different fraud rates |
| `hour` | Extract from `paid_at` | Time-of-day pattern |
| `day_of_week` | Extract from `paid_at` | Weekday vs weekend pattern |
| `month` | Extract from `paid_at` | Seasonal pattern |
| `is_high_amount` | amount > 20,000 | Binary flag for unusually large payments |
| `amount_log` | log1p(amount_pkr) | Normalise right-skewed distribution |

---

## 2. Architecture Overview

```
┌────────────────────────────────────────────────────────┐
│                   USER BROWSER                         │
│               (Streamlit Web App)                      │
└────────────────────┬───────────────────────────────────┘
                     │
┌────────────────────▼───────────────────────────────────┐
│                   app.py                               │
│          (Main Streamlit Dashboard)                    │
│  - Dataset Overview tab                                │
│  - EDA tab                                             │
│  - Model Evaluation tab                                │
│  - Fraud Prediction tab                                │
│  - Prediction History tab                              │
└──────┬────────────────────┬──────────────────┬─────────┘
       │                    │                  │
┌──────▼──────┐  ┌──────────▼──────┐  ┌───────▼────────┐
│  src/       │  │  models/        │  │  database/     │
│  preprocess │  │  fraud_model    │  │  predictions   │
│  .py        │  │  .pkl           │  │  .db (SQLite)  │
│  features   │  │  scaler.pkl     │  │                │
│  .py        │  │  label_enc.pkl  │  └───────┬────────┘
│  predict    │  └─────────────────┘          │
│  .py        │                       ┌───────▼────────┐
└─────────────┘                       │  src/          │
                                      │  database.py   │
                                      └────────────────┘
       │
┌──────▼──────┐
│  logs/      │
│  app.log    │
└─────────────┘
```

---

## 3. ML Model Strategy

### Why Random Forest?
- Handles class imbalance via `class_weight='balanced'`
- Works well with mixed feature types (numeric + encoded categorical)
- Provides feature importance scores (explainability)
- No need to scale features (unlike SVM/Logistic Regression)
- Fast to train on 5,000 rows

### Secondary Model: Logistic Regression
- Simple baseline for comparison
- Fast, interpretable coefficients

### Training Plan
1. Load `data/payments.csv`
2. Engineer features (hour, day, log-amount, encoded method, is_high_amount)
3. Drop non-feature columns (`payment_id`, `booking_id`, `paid_at`, `is_flagged_fraud`)
4. Stratified train-test split (80/20) — preserves 1.16% fraud ratio in both sets
5. Scale numeric features with StandardScaler
6. Train Random Forest with `class_weight='balanced'`
7. Evaluate: PR-AUC, Precision, Recall, F1-score, Confusion Matrix
8. Save trained model + scaler + encoder as `.pkl` files in `models/`

### Why Stratified Split?
With only 59 fraud cases, a random split could put 0 fraud cases in the test set. Stratified split guarantees fraud examples in both train and test sets proportionally.

### Evaluation Metrics (not Accuracy!)
Accuracy is misleading here — a model that predicts "Normal" for everything gets 98.84% accuracy but detects zero fraud. We use:
- **PR-AUC** (Precision-Recall Area Under Curve): best metric for imbalanced data
- **F1-Score**: harmonic mean of Precision and Recall
- **Recall**: how many actual frauds did we catch?
- **Precision**: of predicted frauds, how many were real?
- **Confusion Matrix**: visual breakdown of TP, FP, TN, FN

---

## 4. File Structure

```
Hackathon_2026/
├── app.py                      # Main Streamlit app (all tabs)
├── data/
│   └── payments.csv            # Raw dataset (provided)
├── models/
│   ├── fraud_model.pkl         # Trained Random Forest model
│   ├── scaler.pkl              # StandardScaler
│   └── label_encoder.pkl       # LabelEncoder for payment method
├── src/
│   ├── __init__.py
│   ├── preprocess.py           # Data loading and feature engineering
│   ├── train_model.py          # Model training script
│   ├── predict.py              # Prediction function used by app
│   └── database.py             # SQLite read/write functions
├── database/
│   └── predictions.db          # SQLite database (auto-created)
├── logs/
│   └── app.log                 # Application log file (auto-created)
├── tests/
│   └── test_fraud_detection.py # 5+ documented test cases
├── notebooks/
│   └── eda_analysis.ipynb      # Exploratory analysis notebook
├── docs/
│   ├── architecture.png        # Architecture diagram (Mermaid)
│   ├── synopsis.md             # One-page project synopsis
│   └── presentation.md         # 8-slide presentation outline
├── .env.example                # Environment variables template
├── .gitignore                  # Files to exclude from GitHub
├── README.md                   # Full project documentation
├── requirements.txt            # Python dependencies
└── PROJECT_PLAN.md             # This file
```

---

## 5. Streamlit Dashboard Layout

### Tab 1: Dataset Overview
- Total transactions, fraud count, fraud rate metric cards
- Payment methods breakdown table
- Raw data preview (filterable)

### Tab 2: Exploratory Data Analysis (EDA)
- Fraud vs Normal pie chart
- Amount distribution: fraud vs normal (box plot)
- Fraud by payment method (bar chart)
- Transaction volume over time (line chart)
- Fraud by hour of day (heatmap-style bar)

### Tab 3: Model Evaluation
- PR-AUC score, F1-score, Precision, Recall (metric cards)
- Confusion matrix heatmap
- Precision-Recall curve
- Feature importance bar chart
- Model training info (algorithm, training size, test size)

### Tab 4: Fraud Prediction
- Input: Payment amount (PKR)
- Input: Payment method (dropdown)
- Input: Date/Time of payment
- Button: "Check for Fraud"
- Output: Risk level badge (Low / Medium / High)
- Output: Probability score
- Output: Feature breakdown

### Tab 5: Prediction History
- Table of all past predictions from SQLite
- Columns: timestamp, amount, method, risk level, fraud probability
- Filter by date range, method, risk level

---

## 6. SQLite Schema

```sql
CREATE TABLE prediction_history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT NOT NULL,
    payment_id  TEXT,
    amount_pkr  REAL NOT NULL,
    method      TEXT NOT NULL,
    hour        INTEGER,
    day_of_week INTEGER,
    month       INTEGER,
    fraud_prob  REAL NOT NULL,
    risk_level  TEXT NOT NULL,
    prediction  INTEGER NOT NULL
);
```

---

## 7. Test Cases

| # | Test | Input | Expected Output |
|---|---|---|---|
| TC-01 | High amount fraud signal | amount=100000, method=Raast | High risk (prob > 0.5) |
| TC-02 | Normal low amount | amount=2000, method=JazzCash | Low risk |
| TC-03 | Missing amount input | amount=0 | Validation error raised |
| TC-04 | Invalid method | method="Unknown" | ValueError / handled gracefully |
| TC-05 | SQLite write & read | Insert prediction | Record retrievable from DB |
| TC-06 | Feature engineering | Raw row | Correct hour, day, log-amount extracted |
| TC-07 | Stratified split | Dataset | Both train/test contain fraud examples |

---

## 8. Deployment Plan

### GitHub
- `.gitignore` excludes: `__pycache__/`, `*.pkl`, `logs/`, `database/`, `.env`
- `README.md` with setup instructions
- `requirements.txt` with pinned versions

### Render (Free Tier)
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- Environment variables: set via Render dashboard (not in code)

---

## 9. Phase Checklist

- [x] **Phase 1:** Dataset inspection + PROJECT_PLAN.md
- [ ] **Phase 2:** Data preprocessing + ML model training
- [ ] **Phase 3:** Streamlit application
- [ ] **Phase 4:** SQLite + logging + error handling
- [ ] **Phase 5:** Tests
- [ ] **Phase 6:** Documentation + architecture diagram + synopsis + presentation
- [ ] **Phase 7:** GitHub + Render deployment setup
