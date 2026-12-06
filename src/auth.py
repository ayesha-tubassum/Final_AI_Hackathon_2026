"""Local authentication store for Sahulat AI.

Passwords are never stored directly. PBKDF2-HMAC-SHA256 and a per-user salt
are used, with auth data kept separate from prediction history.
"""
import hashlib
import hmac
import os
import re
import sqlite3
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTH_DIR = os.path.join(BASE_DIR, "database")
AUTH_DB = os.path.join(AUTH_DIR, "auth.db")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

def _connection():
    os.makedirs(AUTH_DIR, exist_ok=True)
    conn = sqlite3.connect(AUTH_DB)
    conn.row_factory = sqlite3.Row
    return conn

def init_auth_db():
    with _connection() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL,
            salt TEXT NOT NULL, created_at TEXT NOT NULL)""")

def validate_registration(full_name, email, password, confirmation):
    if not full_name or len(full_name.strip()) < 2: return "Enter your full name."
    if not EMAIL_RE.match(email.strip().lower()): return "Enter a valid email address."
    if len(password) < 8: return "Password must be at least 8 characters."
    if password != confirmation: return "Passwords do not match."
    return None

def _hash_password(password, salt=None):
    salt = salt or os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 310_000).hex()
    return digest, salt

def create_user(full_name, email, password):
    password_hash, salt = _hash_password(password)
    try:
        with _connection() as conn:
            cur = conn.execute("INSERT INTO users (full_name,email,password_hash,salt,created_at) VALUES (?,?,?,?,?)",
                               (full_name.strip(), email.strip().lower(), password_hash, salt, datetime.now().isoformat(timespec="seconds")))
            return int(cur.lastrowid)
    except sqlite3.IntegrityError:
        return None

def authenticate(email, password):
    with _connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    if not row: return None
    candidate, _ = _hash_password(password, row["salt"])
    if not hmac.compare_digest(candidate, row["password_hash"]): return None
    return {"id": row["id"], "full_name": row["full_name"], "email": row["email"]}

def get_user(user_id):
    with _connection() as conn:
        row = conn.execute("SELECT id, full_name, email FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None

def update_profile(user_id, full_name, new_password=None):
    with _connection() as conn:
        conn.execute("UPDATE users SET full_name = ? WHERE id = ?", (full_name.strip(), user_id))
        if new_password:
            password_hash, salt = _hash_password(new_password)
            conn.execute("UPDATE users SET password_hash = ?, salt = ? WHERE id = ?", (password_hash, salt, user_id))
