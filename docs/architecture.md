# Architecture

```mermaid
flowchart LR
    U[Operator browser] --> S[Streamlit app.py]
    S --> A[src/auth.py]
    A --> AD[(database/auth.db)]
    S --> P[src/predict.py]
    P --> PP[src/preprocess.py]
    P --> M[models/fraud_model.pkl]
    P --> SC[models/scaler.pkl]
    S --> D[data/payments.csv]
    S --> H[src/database.py]
    H --> HD[(database/predictions.db)]
    S --> MM[models/model_metrics.json]
    S --> L[logs/app.log]
```

## Request flow

1. Streamlit starts and initializes the prediction and auth SQLite schemas.
2. An operator creates an account or signs in; passwords are stored as PBKDF2-HMAC-SHA256 hashes with per-user salts.
3. Dashboard pages read real dataset values and saved model metrics.
4. A transaction form calls `predict_fraud`, which uses `build_single_input`, the saved scaler, and the saved Random Forest.
5. The result and timestamp are written to `prediction_history` and shown in the searchable history page.

## Deployment boundary

Model files and the dataset are application inputs and should be versioned or stored in release artifacts. SQLite and logs are runtime state; use persistent storage or a managed database for production durability on Render.
