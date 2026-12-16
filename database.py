"""SQLite data-access layer for the Breast Cancer Diagnosis Support System."""
import json
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE,
    password_hash TEXT    NOT NULL,
    full_name     TEXT    NOT NULL,
    role          TEXT    NOT NULL DEFAULT 'clinician' CHECK (role IN ('admin','clinician')),
    created_at    TEXT    NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS patients (
    patient_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name   TEXT    NOT NULL,
    age         INTEGER NOT NULL CHECK (age BETWEEN 1 AND 120),
    gender      TEXT    NOT NULL CHECK (gender IN ('Female','Male','Other')),
    contact     TEXT,
    created_by  INTEGER NOT NULL REFERENCES users(user_id),
    created_at  TEXT    NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id    INTEGER NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    user_id       INTEGER NOT NULL REFERENCES users(user_id),
    features_json TEXT    NOT NULL,
    result        TEXT    NOT NULL CHECK (result IN ('Benign','Malignant')),
    probability   REAL    NOT NULL,
    confidence    TEXT    NOT NULL,
    model_name    TEXT    NOT NULL,
    notes         TEXT,
    created_at    TEXT    NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS model_metrics (
    metric_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name    TEXT    NOT NULL,
    accuracy      REAL, precision_score REAL, recall REAL, f1 REAL, roc_auc REAL,
    cv_accuracy   REAL, train_time_ms REAL,
    is_selected   INTEGER NOT NULL DEFAULT 0,
    trained_at    TEXT    NOT NULL
);
"""


class Database:
    def __init__(self, path):
        self.path = path

    def connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init(self, metrics=None):
        with self.connect() as c:
            c.executescript(SCHEMA)
            if metrics and not c.execute("SELECT 1 FROM model_metrics LIMIT 1").fetchone():
                for r in metrics["results"]:
                    c.execute(
                        "INSERT INTO model_metrics (model_name, accuracy, precision_score, recall, f1,"
                        " roc_auc, cv_accuracy, train_time_ms, is_selected, trained_at)"
                        " VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (r["model"], r["accuracy"], r["precision"], r["recall"], r["f1"],
                         r["roc_auc"], r["cv_accuracy_mean"], r["train_time_ms"],
                         int(r["selected"]), metrics["trained_at"]))

    # ---- users -----------------------------------------------------------
    def create_user(self, username, password_hash, full_name, role="clinician"):
        with self.connect() as c:
            cur = c.execute("INSERT INTO users (username, password_hash, full_name, role)"
                            " VALUES (?,?,?,?)", (username, password_hash, full_name, role))
            return cur.lastrowid

    def get_user_by_username(self, username):
        with self.connect() as c:
            return c.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()

    def get_user(self, user_id):
        with self.connect() as c:
            return c.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()

    def count_users(self):
        with self.connect() as c:
            return c.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    # ---- patients --------------------------------------------------------
    def add_patient(self, full_name, age, gender, contact, created_by):
        with self.connect() as c:
            cur = c.execute("INSERT INTO patients (full_name, age, gender, contact, created_by)"
                            " VALUES (?,?,?,?,?)", (full_name, age, gender, contact, created_by))
            return cur.lastrowid

    def list_patients(self, search=""):
        q = ("SELECT p.*, (SELECT COUNT(*) FROM predictions pr WHERE pr.patient_id = p.patient_id)"
             " AS n_predictions FROM patients p")
        args = ()
        if search:
            q += " WHERE p.full_name LIKE ?"
            args = (f"%{search}%",)
        with self.connect() as c:
            return c.execute(q + " ORDER BY p.patient_id DESC", args).fetchall()

    def get_patient(self, patient_id):
        with self.connect() as c:
            return c.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()

    def delete_patient(self, patient_id):
        with self.connect() as c:
            c.execute("DELETE FROM patients WHERE patient_id = ?", (patient_id,))

    # ---- predictions -----------------------------------------------------
    def add_prediction(self, patient_id, user_id, features, result, notes=""):
        with self.connect() as c:
            cur = c.execute(
                "INSERT INTO predictions (patient_id, user_id, features_json, result, probability,"
                " confidence, model_name, notes) VALUES (?,?,?,?,?,?,?,?)",
                (patient_id, user_id, json.dumps(features), result["label"],
                 result["probability"], result["confidence"], result["model"], notes))
            return cur.lastrowid

    def list_predictions(self, patient_id=None):
        q = ("SELECT pr.*, p.full_name AS patient_name, u.full_name AS clinician"
             " FROM predictions pr JOIN patients p ON p.patient_id = pr.patient_id"
             " JOIN users u ON u.user_id = pr.user_id")
        args = ()
        if patient_id:
            q += " WHERE pr.patient_id = ?"
            args = (patient_id,)
        with self.connect() as c:
            return c.execute(q + " ORDER BY pr.prediction_id DESC", args).fetchall()

    def get_prediction(self, prediction_id):
        with self.connect() as c:
            return c.execute(
                "SELECT pr.*, p.full_name AS patient_name, p.age, p.gender, u.full_name AS clinician"
                " FROM predictions pr JOIN patients p ON p.patient_id = pr.patient_id"
                " JOIN users u ON u.user_id = pr.user_id WHERE pr.prediction_id = ?",
                (prediction_id,)).fetchone()

    def stats(self):
        with self.connect() as c:
            row = c.execute(
                "SELECT (SELECT COUNT(*) FROM patients) AS patients,"
                " (SELECT COUNT(*) FROM predictions) AS predictions,"
                " (SELECT COUNT(*) FROM predictions WHERE result='Malignant') AS malignant,"
                " (SELECT COUNT(*) FROM predictions WHERE result='Benign') AS benign").fetchone()
            return dict(row)

    def list_model_metrics(self):
        with self.connect() as c:
            return c.execute("SELECT * FROM model_metrics ORDER BY f1 DESC").fetchall()
