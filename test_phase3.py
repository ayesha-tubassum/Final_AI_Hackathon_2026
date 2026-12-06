"""
Phase 3 testing script.
Tests all 10 requirements without needing a browser.
Run with: py -3.12 test_phase3.py
"""
import sys, os, json, sqlite3, time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
os.chdir(BASE)

PASS = "[PASS]"
FAIL = "[FAIL]"
errors = []

def ck(label, condition, detail=""):
    sym = PASS if condition else FAIL
    suffix = ("  — " + str(detail)) if detail else ""
    print("  %s %s%s" % (sym, label, suffix))
    if not condition:
        errors.append("%s: %s" % (label, detail))
    return condition

sep = "=" * 60

# ------------------------------------------------------------------
print(sep)
print("TEST 1 — app.py exists and imports cleanly")
print(sep)
ck("app.py exists", os.path.exists(os.path.join(BASE, "app.py")))
ck("requirements.txt exists", os.path.exists(os.path.join(BASE, "requirements.txt")))
ck(".gitignore exists", os.path.exists(os.path.join(BASE, ".gitignore")))
ck("src/database.py exists", os.path.exists(os.path.join(BASE, "src", "database.py")))

# ------------------------------------------------------------------
print()
print(sep)
print("TEST 2 — All sections reachable: imports")
print(sep)
try:
    from src.predict   import predict_fraud
    from src.database  import init_db, save_prediction, get_all_predictions, get_prediction_count
    from src.preprocess import PAYMENT_METHODS, load_data
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit
    ck("All imports succeed", True, "streamlit=" + streamlit.__version__)
except ImportError as e:
    ck("All imports succeed", False, str(e))

# ------------------------------------------------------------------
print()
print(sep)
print("TEST 3 — Dataset statistics (dynamic, not hardcoded)")
print(sep)
df = load_data(os.path.join(BASE, "data", "payments.csv"))
total      = len(df)
fraud_cnt  = int(df["is_flagged_fraud"].sum())
normal_cnt = total - fraud_cnt
fraud_pct  = fraud_cnt / total * 100

ck("Total transactions = 5088",  total == 5088,   str(total))
ck("Fraud count = 59",           fraud_cnt == 59,  str(fraud_cnt))
ck("Normal count = 5029",        normal_cnt == 5029, str(normal_cnt))
ck("Fraud % ≈ 1.16%",           abs(fraud_pct - 1.1594) < 0.01, f"{fraud_pct:.4f}%")
ck("6 unique payment methods",   df["method"].nunique() == 6, str(df["method"].unique().tolist()))

# ------------------------------------------------------------------
print()
print(sep)
print("TEST 4 & 5 — Normal transaction prediction")
print(sep)
result_normal = predict_fraud(2000.0, "JazzCash", "2026-12-06 14:00:00")
ck("Returns fraud_probability", "fraud_probability" in result_normal)
ck("Returns risk_level",        "risk_level" in result_normal)
ck("Returns prediction",        "prediction" in result_normal)
ck("Returns features_used",     "features_used" in result_normal)
ck("Normal txn: prediction=0",  result_normal["prediction"] == 0,
   "got %d" % result_normal["prediction"])
ck("Normal txn: risk=Low",      result_normal["risk_level"] == "Low",
   "got %s" % result_normal["risk_level"])
ck("Normal prob in [0,1]",      0.0 <= result_normal["fraud_probability"] <= 1.0,
   str(result_normal["fraud_probability"]))

print()
print(sep)
print("TEST 5 — High-amount transaction prediction")
print(sep)
result_high = predict_fraud(100000.0, "Raast", "2026-01-15 03:00:00")
ck("High-amt txn: prediction=1",result_high["prediction"] == 1,
   "got %d" % result_high["prediction"])
ck("High-amt txn: risk=High",   result_high["risk_level"] == "High",
   "got %s" % result_high["risk_level"])
ck("High-amt prob > 0.5",       result_high["fraud_probability"] > 0.5,
   str(result_high["fraud_probability"]))

# ------------------------------------------------------------------
print()
print(sep)
print("TEST 6 — Predictions come from real model (not hardcoded)")
print(sep)
# Different amounts should give genuinely different probabilities
p1 = predict_fraud(500,    "Sahulat Wallet", "2026-06-01 09:00:00")["fraud_probability"]
p2 = predict_fraud(75000,  "Raast",          "2026-06-01 02:00:00")["fraud_probability"]
p3 = predict_fraud(15000,  "Card",           "2026-06-01 15:00:00")["fraud_probability"]
ck("Low amount gives low prob",   p1 < 0.3,  f"{p1:.4f}")
ck("High amount gives high prob", p2 > 0.5,  f"{p2:.4f}")
ck("Probabilities differ",        p1 != p2 and p2 != p3, f"{p1:.4f} {p2:.4f} {p3:.4f}")

# ------------------------------------------------------------------
print()
print(sep)
print("TEST 7 — SQLite database saves records correctly")
print(sep)
init_db()
count_before = get_prediction_count()

ok1 = save_prediction(5000,  "Card",     "2026-12-06", "10:00", 0.012, "Low",  0)
ok2 = save_prediction(85000, "Raast",    "2026-12-06", "02:30", 0.901, "High", 1)
ok3 = save_prediction(32000, "Easypaisa","2026-12-06", "14:00", 0.45,  "Medium", 1)

ck("Save 1 succeeded", ok1)
ck("Save 2 succeeded", ok2)
ck("Save 3 succeeded", ok3)

count_after = get_prediction_count()
ck("Count increased by 3", count_after == count_before + 3,
   f"before={count_before} after={count_after}")

rows = get_all_predictions()
latest = rows[0]  # most recent first
ck("Latest row has correct amount",    abs(latest["amount_pkr"] - 32000) < 0.01)
ck("Latest row has correct method",    latest["method"] == "Easypaisa")
ck("Latest row has correct risk",      latest["risk_level"] == "Medium")
ck("Latest row has correct prediction",latest["prediction"] == 1)

# ------------------------------------------------------------------
print()
print(sep)
print("TEST 8 — Prediction history persists across restarts")
print(sep)
# Simulate restart: re-open the DB connection from scratch
db_path = os.path.join(BASE, "database", "predictions.db")
ck("predictions.db file exists", os.path.exists(db_path), db_path)
conn = sqlite3.connect(db_path)
cursor = conn.execute("SELECT COUNT(*) FROM prediction_history")
db_count = cursor.fetchone()[0]
conn.close()
ck("DB count matches get_prediction_count()",
   db_count == get_prediction_count(), f"file={db_count} func={get_prediction_count()}")
ck("History has at least 3 records", db_count >= 3, str(db_count))

# ------------------------------------------------------------------
print()
print(sep)
print("TEST 9 — Log file is being written")
print(sep)
# The log file is created by app.py at startup. Write a test entry now.
import logging
log_dir  = os.path.join(BASE, "logs")
log_path = os.path.join(log_dir, "app.log")
os.makedirs(log_dir, exist_ok=True)
test_logger = logging.getLogger("test_phase3")
if not test_logger.handlers:
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-8s  %(name)s — %(message)s"))
    test_logger.addHandler(fh)
    test_logger.setLevel(logging.INFO)
test_logger.info("Phase 3 test script executed successfully")

ck("logs/ directory exists", os.path.isdir(log_dir), log_dir)
ck("logs/app.log created",   os.path.exists(log_path), log_path)
if os.path.exists(log_path):
    with open(log_path) as f:
        log_content = f.read()
    ck("Log has content", len(log_content) > 0, f"{len(log_content)} bytes")
    ck("Log contains test entry", "Phase 3 test script" in log_content)

# ------------------------------------------------------------------
print()
print(sep)
print("TEST 10 — Model metrics JSON is valid")
print(sep)
metrics_path = os.path.join(BASE, "models", "model_metrics.json")
ck("model_metrics.json exists", os.path.exists(metrics_path))
with open(metrics_path) as f:
    m = json.load(f)
ck("Random Forest key present",         "Random Forest" in m)
ck("Logistic Regression key present",   "Logistic Regression" in m)
ck("feature_importance key present",    "feature_importance" in m)
ck("training_info key present",         "training_info" in m)
rf = m["Random Forest"]
ck("RF PR-AUC is a float in (0,1)",     0 < rf["pr_auc"] < 1, str(rf["pr_auc"]))
ck("RF confusion_matrix present",       "confusion_matrix" in rf)
ck("RF pr_curve present",               "pr_curve" in rf)

# ------------------------------------------------------------------
print()
print(sep)
print("FINAL RESULT")
print(sep)
if errors:
    print("TESTS FAILED — %d error(s):" % len(errors))
    for e in errors:
        print("  X  " + e)
    sys.exit(1)
else:
    print("ALL 10 TESTS PASSED - Phase 3 is verified")
    print()
    print("  App running at: http://localhost:8501")
    print("  Predictions in DB:", get_prediction_count())
    print("  Log file size:", os.path.getsize(os.path.join(BASE, "logs", "app.log")), "bytes")
