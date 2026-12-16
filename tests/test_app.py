"""
Automated tests for the Breast Cancer Diagnosis Support System.

Each test's docstring is "TC-ID | Type | Input | Expected output"; the build tool
parses these together with the pytest result to fill the report's test-case table.
Run:  python -m pytest tests -v
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app  # noqa: E402
from database import Database  # noqa: E402
from ml.predictor import Predictor  # noqa: E402
from ml.train import FEATURES, load_data  # noqa: E402

X, Y = load_data()
MALIGNANT_SAMPLE = dict(zip(FEATURES, X[np.where(Y == 1)[0][0]]))
BENIGN_SAMPLE = dict(zip(FEATURES, X[np.where(Y == 0)[0][0]]))


@pytest.fixture
def app(tmp_path):
    return create_app({"TESTING": True, "DATABASE": str(tmp_path / "test.sqlite3")})


@pytest.fixture
def client(app):
    return app.test_client()


def register(client, username="drmehta", password="secret123", name="Dr Mehta"):
    return client.post("/register", data={"username": username, "full_name": name,
                                          "password": password, "confirm": password},
                       follow_redirects=True)


def login(client, username="drmehta", password="secret123"):
    return client.post("/login", data={"username": username, "password": password},
                       follow_redirects=True)


def logged_in_with_patient(client):
    register(client)
    login(client)
    client.post("/patients", data={"full_name": "Asha Rao", "age": "45", "gender": "Female"})
    return 1


# ------------------------------------------------------------------ unit tests
def test_dataset_loads(record_property):
    """TC-01 | Unit | Load bundled dataset | 569 samples, 10 features, 212 malignant"""
    record_property("actual", f"{X.shape[0]} samples, {X.shape[1]} features, {int(Y.sum())} malignant")
    assert X.shape == (569, 10)
    assert int(Y.sum()) == 212


def test_predictor_malignant_sample(record_property):
    """TC-02 | Unit | Known malignant measurement vector | Predicted 'Malignant'"""
    p = Predictor()
    clean, errors = p.validate(MALIGNANT_SAMPLE)
    assert not errors
    r = p.predict(clean)
    record_property("actual", f"Predicted '{r['label']}' (P = {r['probability']:.3f})")
    assert p.predict(clean)["label"] == "Malignant"


def test_predictor_benign_sample(record_property):
    """TC-03 | Unit | Known benign measurement vector | Predicted 'Benign'"""
    p = Predictor()
    clean, _ = p.validate(BENIGN_SAMPLE)
    r = p.predict(clean)
    record_property("actual", f"Predicted '{r['label']}' (P = {r['probability']:.3f})")
    assert p.predict(clean)["label"] == "Benign"


def test_probability_range(record_property):
    """TC-04 | Unit | Any valid vector | Probability between 0 and 1"""
    p = Predictor()
    clean, _ = p.validate(MALIGNANT_SAMPLE)
    record_property("actual", f"Probability = {p.predict(clean)['probability']:.4f}")
    assert 0.0 <= p.predict(clean)["probability"] <= 1.0


def test_validation_rejects_text():
    """TC-05 | Unit | 'abc' in mean radius | Validation error returned"""
    p = Predictor()
    bad = dict(BENIGN_SAMPLE, **{"mean radius": "abc"})
    _, errors = p.validate(bad)
    assert any("mean radius" in e for e in errors)


def test_validation_rejects_negative():
    """TC-06 | Unit | -5 in mean area | Validation error returned"""
    p = Predictor()
    _, errors = p.validate(dict(BENIGN_SAMPLE, **{"mean area": "-5"}))
    assert any("negative" in e for e in errors)


def test_out_of_range_warning():
    """TC-07 | Unit | mean radius = 99 (outside training range) | Feature flagged as out of range"""
    p = Predictor()
    clean, _ = p.validate(dict(BENIGN_SAMPLE, **{"mean radius": "99"}))
    assert "mean radius" in p.out_of_range(clean)


def test_database_schema(tmp_path):
    """TC-08 | Unit | Initialise empty database | Four tables created"""
    db = Database(str(tmp_path / "s.sqlite3"))
    db.init()
    with db.connect() as c:
        names = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"users", "patients", "predictions", "model_metrics"} <= names


# ----------------------------------------------------------- integration tests
def test_register_first_user_is_admin(client, app):
    """TC-09 | Integration | Register first account | Account created with role 'admin'"""
    r = register(client)
    assert b"Account created" in r.data
    assert app.extensions["db"].get_user_by_username("drmehta")["role"] == "admin"


def test_duplicate_username(client):
    """TC-10 | Integration | Register same username twice | 'already taken' error shown"""
    register(client)
    assert b"already taken" in register(client).data


def test_password_mismatch(client):
    """TC-11 | Integration | Password and confirm differ | 'do not match' error shown"""
    r = client.post("/register", data={"username": "abc", "full_name": "A", "password": "secret123",
                                       "confirm": "other123"}, follow_redirects=True)
    assert b"do not match" in r.data


def test_password_is_hashed(client, app):
    """TC-12 | Integration | Register with password 'secret123' | Stored value is a hash, not plain text"""
    register(client)
    stored = app.extensions["db"].get_user_by_username("drmehta")["password_hash"]
    assert stored != "secret123" and len(stored) > 30


def test_login_success(client):
    """TC-13 | Integration | Valid username and password | Dashboard displayed"""
    register(client)
    assert b"Dashboard" in login(client).data


def test_login_failure(client):
    """TC-14 | Integration | Wrong password | 'Invalid username or password' shown"""
    register(client)
    assert b"Invalid username or password" in login(client, password="wrong").data


def test_protected_page_requires_login(client, record_property):
    """TC-15 | Integration | Open /predict without login | Redirect to login page"""
    r = client.get("/predict")
    record_property("actual", f"HTTP {r.status_code} -> {r.headers['Location']}")
    assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_add_patient(client):
    """TC-16 | Integration | Name 'Asha Rao', age 45, Female | Patient appears in list"""
    logged_in_with_patient(client)
    assert b"Asha Rao" in client.get("/patients").data


def test_add_patient_invalid_age(client):
    """TC-17 | Integration | Age = 200 | Validation error, patient not saved"""
    register(client)
    login(client)
    r = client.post("/patients", data={"full_name": "X", "age": "200", "gender": "Female"},
                    follow_redirects=True)
    assert b"valid name, age" in r.data


def test_search_patient(client):
    """TC-18 | Integration | Search 'Asha' | Matching patient listed"""
    logged_in_with_patient(client)
    assert b"Asha Rao" in client.get("/patients?q=Asha").data


# ---------------------------------------------------------------- system tests
def test_end_to_end_prediction(client, app):
    """TC-19 | System | Login, add patient, submit malignant sample | Result page shows 'Malignant' and record saved"""
    pid = logged_in_with_patient(client)
    data = {f: str(v) for f, v in MALIGNANT_SAMPLE.items()}
    data["patient_id"] = str(pid)
    r = client.post("/predict", data=data, follow_redirects=True)
    assert b"Malignant" in r.data
    assert app.extensions["db"].stats()["predictions"] == 1


def test_prediction_without_patient(client):
    """TC-20 | System | Submit prediction with no patient selected | 'select a registered patient' error"""
    register(client)
    login(client)
    data = {f: str(v) for f, v in BENIGN_SAMPLE.items()}
    r = client.post("/predict", data=data, follow_redirects=True)
    assert b"select a registered patient" in r.data


def test_history_and_csv_export(client):
    """TC-21 | System | Make a prediction then export CSV | CSV contains header and patient row"""
    pid = logged_in_with_patient(client)
    data = {f: str(v) for f, v in BENIGN_SAMPLE.items()}
    data["patient_id"] = str(pid)
    client.post("/predict", data=data)
    r = client.get("/history/export.csv")
    assert r.mimetype == "text/csv"
    assert b"prediction_id" in r.data and b"Asha Rao" in r.data


def test_model_comparison_page(client):
    """TC-22 | System | Open Model Comparison page | Six algorithms listed"""
    register(client)
    login(client)
    r = client.get("/models")
    for name in [b"Logistic Regression", b"K-Nearest Neighbours", b"Decision Tree",
                 b"Random Forest", b"Support Vector Machine", b"Gaussian Naive Bayes"]:
        assert name in r.data


def test_clinician_cannot_delete(client, record_property):
    """TC-23 | System | Second (non-admin) user tries to delete patient | HTTP 403 Forbidden"""
    logged_in_with_patient(client)
    client.get("/logout")
    register(client, username="nurse1", name="Nurse One")
    login(client, username="nurse1")
    record_property("actual", f"HTTP {client.post('/patients/1/delete').status_code} Forbidden")
    assert client.post("/patients/1/delete").status_code == 403


def test_logout(client):
    """TC-24 | System | Click Logout then open dashboard | Redirected to login"""
    register(client)
    login(client)
    client.get("/logout")
    assert client.get("/").status_code == 302


def test_unknown_page(client, record_property):
    """TC-25 | System | Open /predictions/9999 | 404 error page"""
    register(client)
    login(client)
    record_property("actual", f"HTTP {client.get('/predictions/9999').status_code} error page")
    assert client.get("/predictions/9999").status_code == 404


# ---------------------------------------------------------------- acceptance
def test_model_meets_accuracy_target(record_property):
    """TC-26 | Acceptance | Selected model test metrics | Accuracy >= 90% and recall >= 85%"""
    m = Predictor().metrics
    best = next(r for r in m["results"] if r["selected"])
    record_property("actual", f"Accuracy {best['accuracy']*100:.2f}%, recall {best['recall']*100:.2f}%")
    assert best["accuracy"] >= 0.90 and best["recall"] >= 0.85


def test_prediction_speed(record_property):
    """TC-27 | Acceptance | 100 consecutive predictions | Average time under 50 ms each"""
    import time
    p = Predictor()
    clean, _ = p.validate(BENIGN_SAMPLE)
    start = time.perf_counter()
    for _ in range(100):
        p.predict(clean)
    avg_ms = (time.perf_counter() - start) / 100 * 1000
    record_property("actual", f"Average {avg_ms:.2f} ms per prediction")
    assert avg_ms < 50
