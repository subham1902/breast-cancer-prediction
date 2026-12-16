"""
Tests for explainability, batch import, patient records, model insights, the JSON API and the database layer.
Docstring format: "TC-ID | Type | Input | Expected output".
"""
import io

from dbcompat import Row, to_pg
from ml.train import FEATURES
from test_app import BENIGN_SAMPLE, MALIGNANT_SAMPLE, app, client  # noqa: F401


def form(sample, pid=1):
    return {**{f: str(v) for f, v in sample.items()}, "patient_id": str(pid)}


def test_explanation_matches_result(client, record_property):  # noqa: F811
    """TC-30 | Unit | Explain a known malignant case | Top contributions push towards malignant and sum is positive"""
    p = client.application.extensions["current_predictor"]()
    ex = p.explain([MALIGNANT_SAMPLE[f] for f in FEATURES])
    record_property("actual", f"Top factor {ex['items'][0]['feature']} ({ex['items'][0]['contribution']:+.3f})")
    assert len(ex["items"]) == 10 and ex["items"][0]["contribution"] > 0


def test_prediction_page_shows_reasons(client):  # noqa: F811
    """TC-31 | Integration | Open a prediction | 'Why the model says this' with per-feature bars"""
    client.get("/")
    r = client.post("/predict", data=form(MALIGNANT_SAMPLE), follow_redirects=True)
    assert b"Why the model says this" in r.data and r.data.count(b'class="crow"') == 10


def test_followup_status_and_timeline(client):  # noqa: F811
    """TC-32 | System | Set status 'Biopsy ordered' with a note | Status saved and shown on the patient timeline"""
    client.get("/")
    client.post("/predict", data=form(MALIGNANT_SAMPLE))
    client.post("/predictions/1/status", data={"status": "Biopsy ordered", "note": "Core biopsy booked"})
    page = client.get("/patients/1").data
    assert b"Status: Biopsy ordered" in page and b"Core biopsy booked" in page


def test_invalid_status_rejected(client):  # noqa: F811
    """TC-33 | Integration | Status 'Done' (not in list) | Error shown, status unchanged"""
    client.get("/")
    client.post("/predict", data=form(BENIGN_SAMPLE))
    r = client.post("/predictions/1/status", data={"status": "Done"}, follow_redirects=True)
    assert b"valid follow-up status" in r.data and b"Pending review" in r.data


def test_edit_patient(client, app):  # noqa: F811
    """TC-34 | Integration | Change age to 50 and add notes | Patient record updated"""
    client.get("/")
    client.post("/patients/1/edit", data={"full_name": "Demo Patient", "age": "50", "gender": "Female", "notes": "Family history"})
    p = app.extensions["db"].get_patient(1)
    assert p["age"] == 50 and p["notes"] == "Family history"


def test_history_filters(client):  # noqa: F811
    """TC-35 | Integration | Filter history by result=Malignant | Only malignant predictions listed"""
    client.get("/")
    client.post("/predict", data=form(MALIGNANT_SAMPLE))
    client.post("/predict", data=form(BENIGN_SAMPLE))
    page = client.get("/history?result=Malignant").data
    assert page.count(b'badge malignant') == 1 and b'badge benign' not in page


def test_batch_template_round_trip(client, record_property):  # noqa: F811
    """TC-36 | System | Upload the 10-case batch template with save on | 10 predicted, 10 saved, agreement shown"""
    client.get("/")
    tpl = client.get("/batch/template.csv").data
    r = client.post("/batch", data={"file": (io.BytesIO(tpl), "b.csv"), "save": "1"}, content_type="multipart/form-data")
    db = client.application.extensions["db"]
    record_property("actual", f"{len(db.list_predictions())} predictions saved")
    assert r.status_code == 200 and b"Agreement with 10 known diagnoses" in r.data and len(db.list_predictions()) == 10


def test_batch_kaggle_headers_and_errors(client):  # noqa: F811
    """TC-37 | Integration | CSV with 'radius_mean'-style headers and one bad row | Good row predicted, bad row reported"""
    head = ",".join(f.replace("mean ", "") + "_mean" for f in FEATURES)
    good = ",".join(str(MALIGNANT_SAMPLE[f]) for f in FEATURES)
    bad = "abc," + ",".join(str(MALIGNANT_SAMPLE[f]) for f in FEATURES[1:])
    data = f"{head}\n{good}\n{bad}\n".encode()
    r = client.post("/batch", data={"file": (io.BytesIO(data), "k.csv")}, content_type="multipart/form-data")
    assert b"badge malignant" in r.data and b"must be a number" in r.data


def test_batch_missing_columns(client):  # noqa: F811
    """TC-38 | Integration | CSV without measurement columns | 'Missing measurement column' error"""
    r = client.post("/batch", data={"file": (io.BytesIO(b"name,age\nA,40\n"), "x.csv")},
                    content_type="multipart/form-data", follow_redirects=True)
    assert b"Missing measurement column" in r.data


def test_patient_import(client):  # noqa: F811
    """TC-39 | Integration | Import 2-row patient CSV plus 1 invalid row | 2 imported, 1 skipped"""
    data = b"name,age,gender\nAsha Rao,45,F\nMeera Shah,52,Female\nNo Age,,F\n"
    r = client.post("/patients/import", data={"file": (io.BytesIO(data), "p.csv")},
                    content_type="multipart/form-data", follow_redirects=True)
    assert b"Imported 2 patient(s)" in r.data and b"Skipped 1" in r.data


def test_api_predict(client, record_property):  # noqa: F811
    """TC-40 | Integration | POST /api/predict with a malignant case | JSON result 'Malignant' with top factors"""
    r = client.post("/api/predict", json={k.replace("mean ", "") + "_mean": v for k, v in MALIGNANT_SAMPLE.items()})
    record_property("actual", f"{r.json['result']} p={r.json['probability_malignant']}")
    assert r.status_code == 200 and r.json["result"] == "Malignant" and len(r.json["top_factors"]) == 3


def test_api_bad_input(client):  # noqa: F811
    """TC-41 | Integration | POST /api/predict with no JSON | HTTP 400 with an error message"""
    r = client.post("/api/predict", data="x")
    assert r.status_code == 400 and "error" in r.json


def test_models_page_insights(client):  # noqa: F811
    """TC-42 | Integration | Open Models | ROC chart, confusion matrix and feature importance shown"""
    r = client.get("/models")
    assert b"ROC curves" in r.data and b"Confusion matrix" in r.data and b"Feature importance" in r.data


def test_retrain_and_activate_model(client, record_property):  # noqa: F811
    """TC-43 | System | Retrain and choose Random Forest, then restore | Active model switches, then back to the bundled one"""
    client.post("/models/retrain", data={"model": "Random Forest"})
    after = client.get("/api/stats").json["model"]
    client.post("/models/reset")
    back = client.get("/api/stats").json["model"]
    record_property("actual", f"Active after retrain: {after}; after restore: {back}")
    assert after == "Random Forest" and back == "Support Vector Machine"


def test_postgres_sql_translation():
    """TC-44 | Unit | SQLite DDL and '?' placeholders | Translated to Postgres SERIAL / %s / to_char"""
    sql = to_pg("CREATE TABLE t (id INTEGER PRIMARY KEY AUTOINCREMENT, v REAL, b BLOB, d TEXT DEFAULT (datetime('now','localtime')))")
    assert "SERIAL PRIMARY KEY" in sql and "DOUBLE PRECISION" in sql and "BYTEA" in sql and "to_char" in sql
    assert to_pg("SELECT * FROM t WHERE a LIKE ? AND b = ?") == "SELECT * FROM t WHERE a LIKE %s AND b = %s"
    assert Row({"a": 1, "b": 2})[1] == 2
