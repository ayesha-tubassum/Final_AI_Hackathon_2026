# Sahulat AI - One-page synopsis

## Problem

Digital payments make everyday transactions convenient, but unusual amounts, methods, and timing can indicate fraud. Operations teams need a fast review surface that explains model signals without pretending that a prediction is a confirmed finding.

## Solution

Sahulat AI is a local-first Streamlit fraud-operations workspace. It loads the supplied payment dataset, applies the same engineered features used during training, scores new transactions with the saved Random Forest, and persists each review in SQLite.

## Data and model

The dataset contains 5,088 transactions and 59 flagged fraud records. The model uses seven features: amount, log amount, high-amount flag, hour, day of week, month, and fixed payment-method encoding. Saved evaluation metrics are read from `models/model_metrics.json`.

## User value

Operators can sign in, review portfolio health, inspect method and amount patterns, analyze a payment, compare model metrics, and search prediction history. The UI separates risk scoring from human decision-making and keeps the review trail available after restart.

## Delivery status

The app, model artifacts, preprocessing pipeline, SQLite persistence, executable tests, deployment instructions, architecture, log sample, and presentation outline are included in this repository. The latest verification result is 10/10 fraud tests and 10/10 phase checks passed.
