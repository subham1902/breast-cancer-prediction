# Breast Cancer Diagnosis Support System (BCDSS)

This is a Flask + SQLite web application. It uses a machine learning model to classify a breast mass as
**Benign** or **Malignant** from ten fine needle aspirate (FNA) nucleus measurements. The model is
trained on the Wisconsin Diagnostic Breast Cancer dataset that ships with scikit-learn.

## Run

```
pip install -r requirements.txt
python -m ml.train          # optional: retrain and compare the 6 models
python app.py               # open http://127.0.0.1:5000
python -m pytest tests -v   # 27 automated tests
```

There is no sign-in: the app opens straight to the dashboard as the built-in Demo Clinician, with a Demo Patient ready and example-fill buttons on the prediction form.

## Structure

| Path | Purpose |
|---|---|
| `app.py` | Flask routes for auth, patients, prediction, history and CSV export, and model comparison |
| `database.py` | SQLite schema and data-access functions (parameterised SQL) |
| `ml/train.py` | Trains six classifiers, evaluates them, selects the best one by F1-score and saves it |
| `ml/predictor.py` | Loads the model, validates input and returns label, probability and confidence |
| `templates/`, `static/` | HTML (Jinja2) templates and CSS |
| `tests/test_app.py` | Unit, integration, system and acceptance tests |

This is a decision-support tool for educational use. It does not replace clinical diagnosis.

## Deployment (Vercel)

The app deploys to Vercel as a Python (Flask) function: `wsgi.py` exposes `app`, and `pyproject.toml`
sets `[tool.vercel] entrypoint = "wsgi:app"`. Set a `SECRET_KEY` environment variable in the Vercel project.
On Vercel the SQLite database lives in `/tmp`, so the live demo's data resets whenever the function restarts.

Tests: `pip install -r requirements-dev.txt` then `pytest`.

## Features (v2)

- **Explainability**: every prediction shows how much each measurement pushed the result towards malignant or benign,
  and compares the case with the dataset's benign and malignant averages.
- **Batch & import**: upload a CSV of up to 5,000 cases (headers like `mean radius` or Kaggle-style `radius_mean`),
  get predictions, agreement with known diagnoses, and a results CSV; optionally save them to patient records.
  Import patients from CSV.
- **Patient records**: edit patients and clinical notes, follow-up status per prediction (Pending review, Biopsy ordered,
  Confirmed benign/malignant, Referred, Closed), a patient timeline, filtered history with CSV export and a printable report.
- **Model insights**: ROC curves, confusion matrices and permutation feature importance for all six models; retrain
  from the dataset and choose which model is active (stored in the database).
- **JSON API**: `POST /api/predict` (one case or a list) and `GET /api/stats`.
- **Persistent storage**: set `DATABASE_URL` (PostgreSQL, e.g. Neon) and data survives restarts; without it the app uses SQLite.
