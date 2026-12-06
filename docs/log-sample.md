# Log sample and privacy check

The application log is `logs/app.log`. It records lifecycle events, database initialization, dataset loading, prediction summaries, and failures. It does not log passwords, password hashes, auth tokens, or email addresses.

Representative observed entries:

```text
INFO  sahulat_ai - Process launched - waiting for browser connection on port 8501
INFO  src.database - Database initialised at ...\database\predictions.db
INFO  sahulat_ai - Application started - database ready
INFO  sahulat_ai - Dataset loaded - 5088 rows
INFO  sahulat_ai - Prediction - amount=100000 method=Raast date=2026-01-15 03:00:00 prob=0.9101 risk=High
INFO  src.database - Prediction saved - amount=100000 method=Raast prob=0.9101 risk=High
```

The exact local path and timestamps vary by machine. Runtime logs are ignored by Git.
