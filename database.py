"""Data-access layer for the Breast Cancer Diagnosis Support System (SQLite locally, PostgreSQL when DATABASE_URL is set)."""
import json

from dbcompat import BaseDatabase

STATUSES = ["Pending review", "Biopsy ordered", "Confirmed benign", "Confirmed malignant", "Referred", "Closed"]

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
    notes       TEXT,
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
    status        TEXT    NOT NULL DEFAULT 'Pending review',
    source        TEXT    NOT NULL DEFAULT 'form',
    created_at    TEXT    NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS events (
    event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id    INTEGER NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    prediction_id INTEGER REFERENCES predictions(prediction_id) ON DELETE CASCADE,
    kind          TEXT    NOT NULL,
    detail        TEXT,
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
CREATE TABLE IF NOT EXISTS model_store (
    store_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name    TEXT    NOT NULL,
    blob          BLOB    NOT NULL,
    metrics_json  TEXT    NOT NULL,
    insights_json TEXT    NOT NULL,
    created_at    TEXT    NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE INDEX IF NOT EXISTS ix_predictions_patient ON predictions(patient_id);
CREATE INDEX IF NOT EXISTS ix_events_patient ON events(patient_id)
"""

PRED_SELECT = ("SELECT pr.*, p.full_name AS patient_name, p.age, p.gender, u.full_name AS clinician"
               " FROM predictions pr JOIN patients p ON p.patient_id = pr.patient_id"
               " JOIN users u ON u.user_id = pr.user_id")


class Database(BaseDatabase):
    def init(self, metrics=None):
        with self.connect() as c:
            self.run_schema(c, SCHEMA)
            self.add_columns(c, "patients", [("notes", "TEXT")])
            self.add_columns(c, "predictions", [("status", "TEXT NOT NULL DEFAULT 'Pending review'"),
                                                ("source", "TEXT NOT NULL DEFAULT 'form'")])
            if metrics and not c.execute("SELECT 1 FROM model_metrics LIMIT 1").fetchone():
                self._write_metrics(c, metrics)

    @staticmethod
    def _write_metrics(c, metrics):
        c.execute("DELETE FROM model_metrics")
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
            return c.execute("INSERT INTO users (username, password_hash, full_name, role)"
                             " VALUES (?,?,?,?)", (username, password_hash, full_name, role)).lastrowid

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
    def add_patient(self, full_name, age, gender, contact, created_by, notes=""):
        with self.connect() as c:
            pid = c.execute("INSERT INTO patients (full_name, age, gender, contact, notes, created_by)"
                            " VALUES (?,?,?,?,?,?)", (full_name, age, gender, contact, notes, created_by)).lastrowid
            c.execute("INSERT INTO events (patient_id, kind, detail) VALUES (?,?,?)",
                      (pid, "Registered", f"{full_name}, {age}, {gender}"))
            return pid

    def update_patient(self, patient_id, full_name, age, gender, contact, notes):
        with self.connect() as c:
            c.execute("UPDATE patients SET full_name = ?, age = ?, gender = ?, contact = ?, notes = ?"
                      " WHERE patient_id = ?", (full_name, age, gender, contact, notes, patient_id))
            c.execute("INSERT INTO events (patient_id, kind, detail) VALUES (?,?,?)",
                      (patient_id, "Details updated", None))

    def list_patients(self, search=""):
        q = ("SELECT p.*, (SELECT COUNT(*) FROM predictions pr WHERE pr.patient_id = p.patient_id) AS n_predictions,"
             " (SELECT pr.result FROM predictions pr WHERE pr.patient_id = p.patient_id"
             "  ORDER BY pr.prediction_id DESC LIMIT 1) AS last_result,"
             " (SELECT pr.status FROM predictions pr WHERE pr.patient_id = p.patient_id"
             "  ORDER BY pr.prediction_id DESC LIMIT 1) AS last_status FROM patients p")
        args = ()
        if search:
            q += " WHERE LOWER(p.full_name) LIKE ? OR LOWER(COALESCE(p.contact, '')) LIKE ?"
            args = (f"%{search.lower()}%", f"%{search.lower()}%")
        with self.connect() as c:
            return c.execute(q + " ORDER BY p.patient_id DESC", args).fetchall()

    def get_patient(self, patient_id):
        with self.connect() as c:
            return c.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()

    def delete_patient(self, patient_id):
        with self.connect() as c:
            c.execute("DELETE FROM patients WHERE patient_id = ?", (patient_id,))

    # ---- predictions -----------------------------------------------------
    def add_prediction(self, patient_id, user_id, features, result, notes="", source="form"):
        with self.connect() as c:
            pred_id = c.execute(
                "INSERT INTO predictions (patient_id, user_id, features_json, result, probability,"
                " confidence, model_name, notes, source) VALUES (?,?,?,?,?,?,?,?,?)",
                (patient_id, user_id, json.dumps(features), result["label"],
                 result["probability"], result["confidence"], result["model"], notes, source)).lastrowid
            c.execute("INSERT INTO events (patient_id, prediction_id, kind, detail) VALUES (?,?,?,?)",
                      (patient_id, pred_id, "Prediction",
                       f"{result['label']} ({result['probability'] * 100:.1f}% malignant, {result['confidence']} confidence)"))
            return pred_id

    def set_status(self, prediction_id, status, note):
        with self.connect() as c:
            row = c.execute("SELECT patient_id FROM predictions WHERE prediction_id = ?", (prediction_id,)).fetchone()
            if not row:
                return False
            c.execute("UPDATE predictions SET status = ? WHERE prediction_id = ?", (status, prediction_id))
            c.execute("INSERT INTO events (patient_id, prediction_id, kind, detail) VALUES (?,?,?,?)",
                      (row["patient_id"], prediction_id, f"Status: {status}", note or None))
            return True

    def list_predictions(self, patient_id=None, result=None, status=None, q=None, date_from=None, date_to=None,
                         limit=None):
        sql, args = PRED_SELECT + " WHERE 1=1", []
        if patient_id:
            sql += " AND pr.patient_id = ?"
            args.append(patient_id)
        if result in ("Benign", "Malignant"):
            sql += " AND pr.result = ?"
            args.append(result)
        if status:
            sql += " AND pr.status = ?"
            args.append(status)
        if q:
            sql += " AND LOWER(p.full_name) LIKE ?"
            args.append(f"%{q.lower()}%")
        if date_from:
            sql += " AND pr.created_at >= ?"
            args.append(date_from)
        if date_to:
            sql += " AND pr.created_at <= ?"
            args.append(date_to + " 23:59:59")
        sql += " ORDER BY pr.prediction_id DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self.connect() as c:
            return c.execute(sql, args).fetchall()

    def get_prediction(self, prediction_id):
        with self.connect() as c:
            return c.execute(PRED_SELECT + " WHERE pr.prediction_id = ?", (prediction_id,)).fetchone()

    def events_for(self, patient_id):
        with self.connect() as c:
            return c.execute("SELECT * FROM events WHERE patient_id = ? ORDER BY event_id DESC",
                             (patient_id,)).fetchall()

    def stats(self):
        with self.connect() as c:
            row = dict(c.execute(
                "SELECT (SELECT COUNT(*) FROM patients) AS patients,"
                " (SELECT COUNT(*) FROM predictions) AS predictions,"
                " (SELECT COUNT(*) FROM predictions WHERE result='Malignant') AS malignant,"
                " (SELECT COUNT(*) FROM predictions WHERE result='Benign') AS benign,"
                " (SELECT COUNT(*) FROM predictions WHERE status='Pending review') AS pending,"
                " (SELECT COUNT(*) FROM predictions WHERE result='Malignant' AND status='Pending review')"
                "  AS urgent").fetchone())
            row["by_status"] = {r["status"]: r["n"] for r in c.execute(
                "SELECT status, COUNT(*) AS n FROM predictions GROUP BY status").fetchall()}
            return row

    # ---- models ----------------------------------------------------------
    def list_model_metrics(self):
        with self.connect() as c:
            return c.execute("SELECT * FROM model_metrics ORDER BY f1 DESC").fetchall()

    def save_model(self, name, blob, metrics, insights):
        with self.connect() as c:
            sid = c.execute("INSERT INTO model_store (model_name, blob, metrics_json, insights_json) VALUES (?,?,?,?)",
                            (name, blob, json.dumps(metrics), json.dumps(insights))).lastrowid
            self._write_metrics(c, metrics)
            c.execute("DELETE FROM model_store WHERE store_id < ?", (sid - 4,))  # keep the last 5 versions
            return sid

    def active_model_id(self):
        with self.connect() as c:
            row = c.execute("SELECT MAX(store_id) FROM model_store").fetchone()
            return row[0] if row else None

    def get_model(self, store_id):
        with self.connect() as c:
            return c.execute("SELECT * FROM model_store WHERE store_id = ?", (store_id,)).fetchone()

    def reset_models(self, metrics):
        with self.connect() as c:
            c.execute("DELETE FROM model_store")
            self._write_metrics(c, metrics)
