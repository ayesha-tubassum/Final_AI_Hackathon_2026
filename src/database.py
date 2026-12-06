"""
database.py
===========
Handles all SQLite operations for Sahulat AI.

Responsibilities:
  - Create the predictions table automatically on first run.
  - Insert a new prediction record after every transaction check.
  - Fetch all past prediction records for the history tab.

The database file lives at:  database/predictions.db

It is created automatically — the user does not need to do anything.
"""

import os
import sqlite3
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path setup — always relative to this file's location (src/), so it works
# whether the app is started from the project root or any sub-directory.
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR   = os.path.join(BASE_DIR, "database")
DB_PATH  = os.path.join(DB_DIR, "predictions.db")

# SQL for the predictions table
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT    NOT NULL,
    amount_pkr      REAL    NOT NULL,
    method          TEXT    NOT NULL,
    txn_date        TEXT    NOT NULL,
    txn_time        TEXT    NOT NULL,
    fraud_prob      REAL    NOT NULL,
    risk_level      TEXT    NOT NULL,
    prediction      INTEGER NOT NULL
);
"""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_connection() -> sqlite3.Connection:
    """Return a SQLite connection. Creates the DB file and directory if needed."""
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # rows behave like dicts
    return conn


def init_db() -> None:
    """
    Create the prediction_history table if it does not already exist.
    Safe to call multiple times — uses CREATE TABLE IF NOT EXISTS.
    Called once at app startup.
    """
    try:
        conn = _get_connection()
        conn.execute(CREATE_TABLE_SQL)
        conn.commit()
        conn.close()
        logger.info("Database initialised at %s", DB_PATH)
    except Exception as exc:
        logger.error("Failed to initialise database: %s", exc)
        raise


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def save_prediction(
    amount_pkr: float,
    method: str,
    txn_date: str,
    txn_time: str,
    fraud_prob: float,
    risk_level: str,
    prediction: int,
) -> bool:
    """
    Insert one prediction record into the database.

    Parameters
    ----------
    amount_pkr  : float  — payment amount in PKR
    method      : str    — payment method name
    txn_date    : str    — date of the transaction (YYYY-MM-DD)
    txn_time    : str    — time of the transaction (HH:MM)
    fraud_prob  : float  — model's fraud probability (0.0–1.0)
    risk_level  : str    — "Low", "Medium", or "High"
    prediction  : int    — 0 = Normal, 1 = Fraud

    Returns
    -------
    bool — True if saved successfully, False otherwise.
    """
    try:
        conn = _get_connection()
        conn.execute(
            """
            INSERT INTO prediction_history
                (timestamp, amount_pkr, method, txn_date, txn_time,
                 fraud_prob, risk_level, prediction)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                float(amount_pkr),
                str(method),
                str(txn_date),
                str(txn_time),
                float(fraud_prob),
                str(risk_level),
                int(prediction),
            ),
        )
        conn.commit()
        conn.close()
        logger.info(
            "Prediction saved — amount=%.0f method=%s prob=%.4f risk=%s",
            amount_pkr, method, fraud_prob, risk_level,
        )
        return True
    except Exception as exc:
        logger.error("Failed to save prediction: %s", exc)
        return False


def get_all_predictions() -> list:
    """
    Fetch all past predictions, most recent first.

    Returns
    -------
    list of dict — each row as a plain dictionary.
    """
    try:
        conn = _get_connection()
        cursor = conn.execute(
            """
            SELECT id, timestamp, amount_pkr, method,
                   txn_date, txn_time, fraud_prob, risk_level, prediction
            FROM   prediction_history
            ORDER  BY id DESC
            """
        )
        rows = [dict(row) for row in cursor.fetchall()]
        conn.close()
        logger.debug("Fetched %d prediction records", len(rows))
        return rows
    except Exception as exc:
        logger.error("Failed to fetch predictions: %s", exc)
        return []


def get_prediction_count() -> int:
    """Return the total number of predictions stored in the database."""
    try:
        conn = _get_connection()
        count = conn.execute(
            "SELECT COUNT(*) FROM prediction_history"
        ).fetchone()[0]
        conn.close()
        return int(count)
    except Exception:
        return 0
