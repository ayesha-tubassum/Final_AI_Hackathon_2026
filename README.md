# Sahulat AI Fraud Detection

Sahulat AI is a Streamlit fraud-operations workspace for Pakistani payment transactions. It combines a saved Random Forest model, consistent feature engineering, interactive analytics, secure local authentication, SQLite prediction history, and model evaluation reporting.

## Quick start

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Render start command:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
```

The app loads `data/payments.csv`, `models/fraud_model.pkl`, `models/scaler.pkl`, and `models/model_metrics.json` using paths relative to the project root. The trained artifacts must be committed to Git or stored with Git LFS.

## Workspace features

- Signup and login with PBKDF2-HMAC-SHA256 password hashing and a separate `database/auth.db`.
- Overview cards calculated from the dataset and saved prediction count.
- Interactive fraud analytics by outcome, payment method, amount, and time.
- Live transaction analysis using the existing preprocessing and Random Forest model.
- Model performance from the saved metrics JSON; no dashboard metrics are fabricated.
- Searchable and filterable SQLite prediction history.
- Account profile and password update screen.

## Verification

Run the executable test suite:

```bash
python tests/test_fraud_detection.py
python test_phase3.py
```

The latest observed run is documented in [`docs/test-results.md`](docs/test-results.md). It passed 12/12 fraud-detection cases and 10/10 phase checks. `pytest` is optional because the project test file is also a standalone runner; install it from `requirements-dev.txt` if you want a conventional test runner.

## AI tools used

The project documentation and implementation workflow explicitly used: **Kiro, Codex, Claude, ChatGPT, and Gemini**. These tools assisted with planning, code review, UI/UX iteration, testing support, and documentation. The trained model artifacts and reported evaluation metrics remain project outputs and are not represented as AI-generated claims.

## Known limitations

- Password recovery is not email-enabled; the local UI explains that an administrator must reset the account securely.
- SQLite files and logs are intentionally ignored by Git. Render's local filesystem is ephemeral unless a persistent disk is attached, so production deployment should use a managed database or Render persistent disk.
- The Random Forest was trained on the supplied dataset; model quality depends on that dataset and should be monitored with new labeled data.
- No decision should be treated as confirmed fraud without human review.

See [`docs/synopsis.md`](docs/synopsis.md), [`docs/architecture.md`](docs/architecture.md), [`docs/log-sample.md`](docs/log-sample.md), and [`docs/presentation-outline.md`](docs/presentation-outline.md) for the handoff materials.
