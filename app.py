"""
Breast Cancer Diagnosis Support System - Flask web application.

Run:   python app.py      then open http://127.0.0.1:5000
No sign-in: every visitor works as the built-in demo clinician.
"""
import csv
import io
import json
import os

from flask import (Flask, Response, abort, flash, redirect, render_template,
                   request, session, url_for)

from database import Database
from ml.predictor import FEATURE_HELP, Predictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Two reference cases from the Wisconsin Diagnostic dataset, used by the "Fill example" buttons.
EXAMPLES = {
    "benign": [13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781, 0.1885, 0.05766],
    "malignant": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871],
}


def create_app(test_config=None):
    # On Vercel the filesystem is read-only except /tmp, so keep the SQLite file there (demo data resets).
    instance_dir = os.path.join("/tmp", "instance") if os.environ.get("VERCEL") else os.path.join(BASE_DIR, "instance")
    app = Flask(__name__, instance_path=instance_dir)
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY", "change-this-secret-key-in-production"),
        DATABASE=os.path.join(app.instance_path, "bcdss.sqlite3"),
    )
    if test_config:
        app.config.update(test_config)
    os.makedirs(app.instance_path, exist_ok=True)

    predictor = Predictor()
    db = Database(app.config["DATABASE"])
    db.init(predictor.metrics)
    app.extensions["db"] = db
    app.extensions["predictor"] = predictor

    # ---------------------------------------------------------------- helpers
    @app.context_processor
    def inject_user():
        user = db.get_user(session["user_id"]) if "user_id" in session else None
        return {"current_user": user}

    # ---------------------------------------------------------------- demo user (no sign-in)
    @app.before_request
    def use_demo_user():
        """No sign-in needed: every visitor works as the built-in demo user."""
        if request.endpoint == "static":
            return
        if "user_id" in session and db.get_user(session["user_id"]):
            return
        user = db.get_user_by_username("clinician")
        if user is None:
            try:
                db.create_user("clinician", "!", "Demo Clinician", "admin")
            except Exception:  # created by a parallel request
                pass
            user = db.get_user_by_username("clinician")
        session["user_id"] = user["user_id"]
        if not db.list_patients():
            db.add_patient("Demo Patient", 45, "Female", "", user["user_id"])

    # ---------------------------------------------------------------- pages
    @app.route("/")
    def dashboard():
        return render_template("dashboard.html", stats=db.stats(),
                               recent=db.list_predictions()[:5],
                               model_name=predictor.model_name,
                               selected=next(r for r in predictor.metrics["results"] if r["selected"]))

    @app.route("/patients", methods=["GET", "POST"])
    def patients():
        if request.method == "POST":
            name = request.form.get("full_name", "").strip()
            gender = request.form.get("gender", "")
            contact = request.form.get("contact", "").strip()
            try:
                age = int(request.form.get("age", ""))
            except ValueError:
                age = 0
            if not name or not 1 <= age <= 120 or gender not in ("Female", "Male", "Other"):
                flash("Please enter a valid name, age (1-120) and gender.", "danger")
            else:
                pid = db.add_patient(name, age, gender, contact, session["user_id"])
                flash(f"Patient '{name}' registered (ID {pid}).", "success")
                return redirect(url_for("patients"))
        search = request.args.get("q", "").strip()
        return render_template("patients.html", patients=db.list_patients(search), search=search)

    @app.route("/patients/<int:patient_id>")
    def patient_detail(patient_id):
        patient = db.get_patient(patient_id) or abort(404)
        return render_template("patient_detail.html", patient=patient,
                               predictions=db.list_predictions(patient_id))

    @app.route("/patients/<int:patient_id>/delete", methods=["POST"])
    def delete_patient(patient_id):
        user = db.get_user(session["user_id"])
        if user["role"] != "admin":
            abort(403)
        db.delete_patient(patient_id)
        flash("Patient and their prediction records were deleted.", "info")
        return redirect(url_for("patients"))

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        all_patients = db.list_patients()
        values = {}
        if request.method == "POST":
            values = {f: request.form.get(f, "") for f in predictor.features}
            try:
                patient_id = int(request.form.get("patient_id", ""))
            except ValueError:
                patient_id = None
            clean, errors = predictor.validate(values)
            if not patient_id or not db.get_patient(patient_id):
                errors.insert(0, "Please select a registered patient.")
            if errors:
                for e in errors:
                    flash(e, "danger")
            else:
                result = predictor.predict(clean)
                warn = predictor.out_of_range(clean)
                notes = ("Out-of-range features: " + ", ".join(warn)) if warn else ""
                pred_id = db.add_prediction(patient_id, session["user_id"],
                                            dict(zip(predictor.features, clean)), result, notes)
                return redirect(url_for("prediction_detail", prediction_id=pred_id))
        return render_template("predict.html", patients=all_patients, features=predictor.features,
                               help=FEATURE_HELP, ranges=predictor.ranges, values=values, examples=EXAMPLES,
                               selected_patient=request.args.get("patient_id", type=int)
                               or (all_patients[0]["patient_id"] if len(all_patients) == 1 else None))

    @app.route("/predictions/<int:prediction_id>")
    def prediction_detail(prediction_id):
        pred = db.get_prediction(prediction_id) or abort(404)
        return render_template("prediction_detail.html", p=pred,
                               features=json.loads(pred["features_json"]))

    @app.route("/history")
    def history():
        return render_template("history.html", predictions=db.list_predictions())

    @app.route("/history/export.csv")
    def export_csv():
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["prediction_id", "patient", "result", "probability_malignant",
                         "confidence", "model", "clinician", "created_at"])
        for p in db.list_predictions():
            writer.writerow([p["prediction_id"], p["patient_name"], p["result"], p["probability"],
                             p["confidence"], p["model_name"], p["clinician"], p["created_at"]])
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=predictions.csv"})

    @app.route("/models")
    def models():
        return render_template("models.html", metrics=db.list_model_metrics(),
                               info=predictor.metrics)

    @app.errorhandler(403)
    def forbidden(_e):
        return render_template("error.html", code=403, message="You do not have permission."), 403

    @app.errorhandler(404)
    def not_found(_e):
        return render_template("error.html", code=404, message="Page not found."), 404

    return app


if __name__ == "__main__":
    create_app().run(debug=False, host="127.0.0.1", port=5000)
