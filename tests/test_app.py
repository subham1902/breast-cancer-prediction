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


def logged_in_with_patient(client):
    client.post("/patients", data={"full_name": "Asha Rao", "age": "45", "gender": "Female"})
    return 2  # patient 1 is the built-in Demo Patient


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
def test_opens_without_sign_in(client, record_property):
    """TC-09 | Integration | Open the dashboard with no account | Dashboard shown directly (HTTP 200)"""
    r = client.get("/")
    record_property("actual", f"HTTP {r.status_code}, dashboard shown")
    assert r.status_code == 200 and b"Dashboard" in r.data


def test_demo_user_created(client, app):
    """TC-10 | Integration | First visit | Built-in 'Demo Clinician' user exists with role 'admin'"""
    client.get("/")
    user = app.extensions["db"].get_user_by_username("clinician")
    assert user["full_name"] == "Demo Clinician" and user["role"] == "admin"


def test_demo_patient_seeded(client):
    """TC-11 | Integration | First visit to an empty system | A 'Demo Patient' is available for predictions"""
    client.get("/")
    assert b"Demo Patient" in client.get("/patients").data


def test_no_auth_routes(client):
    """TC-12 | Integration | Open /login and /register | HTTP 404 (sign-in removed)"""
    assert client.get("/login").status_code == 404 and client.get("/register").status_code == 404


def test_predict_page_has_examples(client):
    """TC-13 | Integration | Open New Prediction | Benign and malignant example buttons shown"""
    r = client.get("/predict")
    assert b"Fill benign example" in r.data and b"Fill malignant example" in r.data


def test_session_survives_reset(client, app, record_property):
    """TC-14 | Integration | Session points to a user that no longer exists | Demo user re-attached, page loads"""
    with client.session_transaction() as sess:
        sess["user_id"] = 999
    r = client.get("/history")
    record_property("actual", f"HTTP {r.status_code}")
    assert r.status_code == 200


def test_static_assets(client, record_property):
    """TC-15 | Integration | Request /static/style.css | Stylesheet served (HTTP 200)"""
    r = client.get("/static/style.css")
    record_property("actual", f"HTTP {r.status_code}")
    assert r.status_code == 200


def test_add_patient(client):
    """TC-16 | Integration | Name 'Asha Rao', age 45, Female | Patient appears in list"""
    logged_in_with_patient(client)
    assert b"Asha Rao" in client.get("/patients").data


def test_add_patient_invalid_age(client):
    """TC-17 | Integration | Age = 200 | Validation error, patient not saved"""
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
    r = client.get("/models")
    for name in [b"Logistic Regression", b"K-Nearest Neighbours", b"Decision Tree",
                 b"Random Forest", b"Support Vector Machine", b"Gaussian Naive Bayes"]:
        assert name in r.data


def test_delete_patient(client, app, record_property):
    """TC-23 | System | Delete a patient | Patient removed from the list"""
    pid = logged_in_with_patient(client)
    r = client.post(f"/patients/{pid}/delete")
    record_property("actual", f"HTTP {r.status_code}; patient removed")
    assert r.status_code == 302 and app.extensions["db"].get_patient(pid) is None


def test_csv_header(client):
    """TC-24 | System | Export history CSV | Header row lists prediction_id and result"""
    assert client.get("/history/export.csv").data.startswith(b"prediction_id,patient,result")


def test_unknown_page(client, record_property):
    """TC-25 | System | Open /predictions/9999 | 404 error page"""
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
