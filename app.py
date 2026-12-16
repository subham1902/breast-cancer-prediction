"""
Breast Cancer Diagnosis Support System - Flask web application.

Run:   python app.py      then open http://127.0.0.1:5000
No sign-in: every visitor works as the built-in demo clinician.
Data is stored in SQLite locally, or in PostgreSQL when DATABASE_URL / POSTGRES_URL is set.
"""
import csv
import io
import json
import os
import re

from flask import (Flask, Response, abort, flash, jsonify, redirect, render_template,
                   request, session, url_for)

from database import STATUSES, Database
from dbcompat import database_url
from ml.insights import INSIGHTS_PATH, build, dump_model
from ml.predictor import FEATURE_HELP, Predictor
from ml.train import FEATURES, load_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_BATCH_ROWS = 5000

# Two reference cases from the Wisconsin Diagnostic dataset, used by the "Fill example" buttons.
EXAMPLES = {
    "benign": [13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781, 0.1885, 0.05766],
    "malignant": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871],
}
GENDERS = ("Female", "Male", "Other")


def _words(header):
    """'radius_mean', 'Mean Radius' and 'mean-radius' all become {'mean', 'radius'}."""
    return frozenset(re.sub(r"[^a-z0-9]+", " ", str(header).lower()).split())


FEATURE_KEYS = {_words(f): f for f in FEATURES}
EXTRA_KEYS = {
    "name": [{"name"}, {"full", "name"}, {"patient", "name"}, {"patient"}],
    "age": [{"age"}],
    "gender": [{"gender"}, {"sex"}],
    "contact": [{"contact"}, {"phone"}, {"mobile"}, {"email"}],
    "notes": [{"notes"}, {"note"}, {"remarks"}],
    "patient_id": [{"patient", "id"}, {"patientid"}],
    "diagnosis": [{"diagnosis"}, {"label"}, {"target"}, {"actual"}],
}


def map_headers(headers):
    """CSV header -> feature name or one of the extra fields."""
    out = {}
    for h in headers:
        w = _words(h)
        if w in FEATURE_KEYS:
            out[h] = FEATURE_KEYS[w]
            continue
        for key, options in EXTRA_KEYS.items():
            if any(w == frozenset(o) for o in options):
                out.setdefault(h, key)
                break
    return out


def read_csv_upload(file_storage):
    raw = file_storage.read()
    if not raw:
        raise ValueError("The file is empty.")
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.DictReader(io.StringIO(text), dialect=dialect))
    if not rows:
        raise ValueError("No data rows found under the header.")
    return rows


def norm_gender(v):
    v = str(v or "").strip().lower()
    return {"f": "Female", "female": "Female", "m": "Male", "male": "Male"}.get(v, "Other" if v else "Female")


def norm_diagnosis(v):
    v = str(v or "").strip().lower()
    if v in ("m", "malignant", "1", "yes"):
        return "Malignant"
    if v in ("b", "benign", "0", "no"):
        return "Benign"
    return None


def create_app(test_config=None):
    # On Vercel the filesystem is read-only except /tmp; the SQLite fallback lives there (Postgres is preferred).
    instance_dir = os.path.join("/tmp", "instance") if os.environ.get("VERCEL") else os.path.join(BASE_DIR, "instance")
    app = Flask(__name__, instance_path=instance_dir)
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY", "change-this-secret-key-in-production"),
        DATABASE=os.path.join(app.instance_path, "bcdss.sqlite3"),
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,
    )
    if test_config:
        app.config.update(test_config)
    os.makedirs(app.instance_path, exist_ok=True)
    app.config.setdefault("DATABASE_URL", None if app.config.get("TESTING") else database_url())

    bundled = Predictor()
    db = Database(app.config["DATABASE"], url=app.config["DATABASE_URL"])
    db.init(bundled.metrics)
    state = {"predictor": bundled}
    app.extensions["db"] = db

    with open(INSIGHTS_PATH, encoding="utf-8") as fh:
        bundled_insights = json.load(fh)

    def current_predictor():
        """The active model: the newest one stored in the database, else the bundled file."""
        sid = db.active_model_id()
        p = state["predictor"]
        if sid != p.version:
            if sid is None:
                p = bundled
            else:
                row = db.get_model(sid)
                p = Predictor.from_blob(row["blob"], json.loads(row["metrics_json"]), sid)
            state["predictor"] = p
        return p

    def current_insights():
        sid = db.active_model_id()
        return json.loads(db.get_model(sid)["insights_json"]) if sid else bundled_insights

    app.extensions["predictor"] = bundled
    app.extensions["current_predictor"] = current_predictor

    # ---------------------------------------------------------------- helpers
    @app.context_processor
    def inject_user():
        user = db.get_user(session["user_id"]) if "user_id" in session else None
        return {"current_user": user, "STATUSES": STATUSES}

    @app.template_filter("pct")
    def pct(v, digits=1):
        try:
            return f"{float(v) * 100:.{digits}f}%"
        except (TypeError, ValueError):
            return v

    # ---------------------------------------------------------------- demo user (no sign-in)
    @app.before_request
    def use_demo_user():
        """No sign-in needed: every visitor works as the built-in demo user."""
        if request.endpoint == "static" or request.path.startswith("/api/"):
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

    def demo_user_id():
        user = db.get_user_by_username("clinician")
        if user is None:
            db.create_user("clinician", "!", "Demo Clinician", "admin")
            user = db.get_user_by_username("clinician")
        return user["user_id"]

    def patient_form(form):
        name, gender = form.get("full_name", "").strip(), form.get("gender", "")
        try:
            age = int(form.get("age", ""))
        except ValueError:
            age = 0
        if not name or not 1 <= age <= 120 or gender not in GENDERS:
            return None
        return {"full_name": name[:120], "age": age, "gender": gender,
                "contact": form.get("contact", "").strip()[:120], "notes": form.get("notes", "").strip()[:2000]}

    # ---------------------------------------------------------------- pages
    @app.route("/")
    def dashboard():
        predictor = current_predictor()
        return render_template("dashboard.html", stats=db.stats(),
                               recent=db.list_predictions(limit=6),
                               urgent=db.list_predictions(result="Malignant", status="Pending review", limit=6),
                               model_name=predictor.model_name,
                               selected=next(r for r in predictor.metrics["results"] if r["selected"]))

    @app.route("/patients", methods=["GET", "POST"])
    def patients():
        if request.method == "POST":
            data = patient_form(request.form)
            if not data:
                flash("Please enter a valid name, age (1-120) and gender.", "danger")
            else:
                pid = db.add_patient(data["full_name"], data["age"], data["gender"], data["contact"],
                                     session["user_id"], data["notes"])
                flash(f"Patient '{data['full_name']}' registered (ID {pid}).", "success")
                return redirect(url_for("patients"))
        search = request.args.get("q", "").strip()
        return render_template("patients.html", patients=db.list_patients(search), search=search)

    @app.route("/patients/import", methods=["POST"])
    def import_patients():
        f = request.files.get("file")
        if not f or not f.filename:
            flash("Choose a CSV file to import.", "danger")
            return redirect(url_for("patients"))
        try:
            rows = read_csv_upload(f)
        except ValueError as exc:
            flash(str(exc), "danger")
            return redirect(url_for("patients"))
        cols = map_headers(rows[0].keys())
        inv = {v: k for k, v in cols.items()}
        if "name" not in inv or "age" not in inv:
            flash("The CSV needs at least 'name' and 'age' columns (optional: gender, contact, notes).", "danger")
            return redirect(url_for("patients"))
        added, skipped = 0, []
        for i, r in enumerate(rows[:MAX_BATCH_ROWS], 2):
            data = patient_form({"full_name": r.get(inv["name"], ""), "age": r.get(inv["age"], ""),
                                 "gender": norm_gender(r.get(inv.get("gender"), "")),
                                 "contact": r.get(inv.get("contact"), "") or "", "notes": r.get(inv.get("notes"), "") or ""})
            if data:
                db.add_patient(data["full_name"], data["age"], data["gender"], data["contact"],
                               session["user_id"], data["notes"])
                added += 1
            else:
                skipped.append(str(i))
        msg = f"Imported {added} patient(s)."
        if skipped:
            msg += f" Skipped {len(skipped)} row(s) with a missing name or invalid age: line {', '.join(skipped[:10])}."
        flash(msg, "success" if added else "warning")
        return redirect(url_for("patients"))

    @app.route("/patients/<int:patient_id>")
    def patient_detail(patient_id):
        patient = db.get_patient(patient_id) or abort(404)
        return render_template("patient_detail.html", patient=patient,
                               predictions=db.list_predictions(patient_id),
                               events=db.events_for(patient_id))

    @app.route("/patients/<int:patient_id>/edit", methods=["GET", "POST"])
    def edit_patient(patient_id):
        patient = db.get_patient(patient_id) or abort(404)
        if request.method == "POST":
            data = patient_form(request.form)
            if not data:
                flash("Please enter a valid name, age (1-120) and gender.", "danger")
            else:
                db.update_patient(patient_id, data["full_name"], data["age"], data["gender"], data["contact"],
                                  data["notes"])
                flash("Patient details saved.", "success")
                return redirect(url_for("patient_detail", patient_id=patient_id))
        return render_template("patient_edit.html", patient=patient)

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
        predictor = current_predictor()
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
        features = json.loads(pred["features_json"])
        predictor = current_predictor()
        explanation = predictor.explain([float(features[f]) for f in predictor.features])
        return render_template("prediction_detail.html", p=pred, features=features, ex=explanation,
                               current_model=predictor.model_name)

    @app.route("/predictions/<int:prediction_id>/status", methods=["POST"])
    def update_status(prediction_id):
        status = request.form.get("status", "")
        if status not in STATUSES:
            flash("Choose a valid follow-up status.", "danger")
        elif db.set_status(prediction_id, status, request.form.get("note", "").strip()[:1000]):
            flash(f"Follow-up status set to '{status}'.", "success")
        else:
            abort(404)
        nxt = request.form.get("next", "")
        return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//")
                        else url_for("prediction_detail", prediction_id=prediction_id))

    @app.route("/predictions/<int:prediction_id>/report")
    def prediction_report(prediction_id):
        pred = db.get_prediction(prediction_id) or abort(404)
        features = json.loads(pred["features_json"])
        predictor = current_predictor()
        explanation = predictor.explain([float(features[f]) for f in predictor.features])
        return render_template("prediction_report.html", p=pred, features=features, ex=explanation,
                               events=[e for e in db.events_for(pred["patient_id"])
                                       if e["prediction_id"] == prediction_id])

    def history_filters():
        a = request.args
        return {"result": a.get("result") or None, "status": a.get("status") or None,
                "q": a.get("q", "").strip() or None, "date_from": a.get("from") or None,
                "date_to": a.get("to") or None}

    @app.route("/history")
    def history():
        f = history_filters()
        return render_template("history.html", predictions=db.list_predictions(**f), f=f,
                               args={k: v for k, v in request.args.items() if v})

    @app.route("/history/export.csv")
    def export_csv():
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["prediction_id", "patient", "result", "probability_malignant",
                         "confidence", "status", "model", "clinician", "created_at"] + FEATURES)
        for p in db.list_predictions(**history_filters()):
            feats = json.loads(p["features_json"])
            writer.writerow([p["prediction_id"], p["patient_name"], p["result"], p["probability"],
                             p["confidence"], p["status"], p["model_name"], p["clinician"], p["created_at"]]
                            + [feats.get(f, "") for f in FEATURES])
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=predictions.csv"})

    # ---------------------------------------------------------------- batch predictions
    @app.route("/batch", methods=["GET", "POST"])
    def batch():
        if request.method == "GET":
            return render_template("batch.html", result=None, features=FEATURES)
        predictor = current_predictor()
        f = request.files.get("file")
        if not f or not f.filename:
            flash("Choose a CSV file with one case per row.", "danger")
            return redirect(url_for("batch"))
        try:
            rows = read_csv_upload(f)
        except ValueError as exc:
            flash(str(exc), "danger")
            return redirect(url_for("batch"))
        cols = map_headers(rows[0].keys())
        inv = {}
        for h, k in cols.items():
            inv.setdefault(k, h)
        missing = [feat for feat in predictor.features if feat not in inv]
        if missing:
            flash("Missing measurement column(s): " + ", ".join(missing) +
                  ". Download the template to see the expected headers.", "danger")
            return redirect(url_for("batch"))
        if len(rows) > MAX_BATCH_ROWS:
            flash(f"Only the first {MAX_BATCH_ROWS} rows were processed.", "warning")
            rows = rows[:MAX_BATCH_ROWS]
        save = bool(request.form.get("save"))
        good, out, errors = [], [], 0
        for i, r in enumerate(rows, 2):
            clean, errs = predictor.validate({feat: (r.get(inv[feat]) or "").strip() for feat in predictor.features})
            item = {"line": i, "name": (r.get(inv.get("name")) or "").strip() if "name" in inv else "",
                    "age": (r.get(inv.get("age")) or "").strip() if "age" in inv else "",
                    "gender": norm_gender(r.get(inv.get("gender"))) if "gender" in inv else "",
                    "truth": norm_diagnosis(r.get(inv.get("diagnosis"))) if "diagnosis" in inv else None,
                    "patient_id": (r.get(inv.get("patient_id")) or "").strip() if "patient_id" in inv else "",
                    "values": clean, "errors": errs}
            if errs:
                errors += 1
            else:
                good.append(item)
            out.append(item)
        if good:
            probs = predictor.probabilities([g["values"] for g in good])
            for g, p in zip(good, probs):
                g["probability"] = round(float(p), 4)
                g["result"], g["confidence"] = predictor.label_for(float(p))
                g["out_of_range"] = predictor.out_of_range(g["values"])
        saved = 0
        if save and good:
            uid = session["user_id"]
            for g in good:
                pid = None
                if g["patient_id"].isdigit() and db.get_patient(int(g["patient_id"])):
                    pid = int(g["patient_id"])
                else:
                    try:
                        age = int(float(g["age"]))
                    except ValueError:
                        age = 0
                    if 1 <= age <= 120:
                        pid = db.add_patient(g["name"] or f"Batch case (line {g['line']})", age,
                                             g["gender"] or "Female", "", uid)
                if pid:
                    db.add_prediction(pid, uid, dict(zip(predictor.features, g["values"])),
                                      {"label": g["result"], "probability": g["probability"],
                                       "confidence": g["confidence"], "model": predictor.model_name},
                                      ("Out-of-range features: " + ", ".join(g["out_of_range"]))
                                      if g["out_of_range"] else "", source="batch")
                    g["saved_to"] = pid
                    saved += 1
        truth = [g for g in good if g["truth"]]
        agree = sum(1 for g in truth if g["truth"] == g["result"])
        summary = {"rows": len(out), "predicted": len(good), "errors": errors, "saved": saved,
                   "malignant": sum(1 for g in good if g["result"] == "Malignant"),
                   "benign": sum(1 for g in good if g["result"] == "Benign"),
                   "with_truth": len(truth), "agree": agree,
                   "accuracy": round(agree / len(truth), 4) if truth else None,
                   "missed_malignant": sum(1 for g in truth if g["truth"] == "Malignant" and g["result"] == "Benign")}
        if save and saved < len(good):
            flash(f"{len(good) - saved} case(s) were not saved because they have no valid age or patient_id.", "warning")
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["line", "name", "age", "gender", "result", "probability_malignant", "confidence",
                    "actual_diagnosis", "out_of_range", "errors"] + FEATURES)
        for g in out:
            w.writerow([g["line"], g["name"], g["age"], g["gender"], g.get("result", ""), g.get("probability", ""),
                        g.get("confidence", ""), g["truth"] or "", "; ".join(g.get("out_of_range", [])),
                        "; ".join(g["errors"])] + (g["values"] if not g["errors"] else [""] * len(FEATURES)))
        return render_template("batch.html", result=out, summary=summary, csv_text=buf.getvalue(),
                               features=FEATURES, filename=f.filename)

    @app.route("/batch/template.csv")
    def batch_template():
        X, y = load_data()
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["name", "age", "gender"] + FEATURES + ["diagnosis"])
        picks = [i for i in range(len(y)) if y[i] == 1][:5] + [i for i in range(len(y)) if y[i] == 0][:5]
        for n, i in enumerate(picks, 1):
            w.writerow([f"Sample case {n}", 40 + n, "Female"] + [round(float(v), 5) for v in X[i]]
                       + ["M" if y[i] else "B"])
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=batch_template.csv"})

    @app.route("/patients/template.csv")
    def patients_template():
        return Response("name,age,gender,contact,notes\nAsha Rao,45,Female,,Referred by Dr Mehta\n"
                        "Meera Shah,52,Female,,\n", mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=patients_template.csv"})

    # ---------------------------------------------------------------- models
    @app.route("/models")
    def models():
        predictor = current_predictor()
        insights = current_insights()
        names = [r["model"] for r in predictor.metrics["results"]]
        chosen = request.args.get("model") if request.args.get("model") in names else predictor.model_name
        return render_template("models.html", metrics=db.list_model_metrics(), info=predictor.metrics,
                               insights=insights, chosen=chosen, active=predictor.model_name,
                               results={r["model"]: r for r in predictor.metrics["results"]},
                               stored=predictor.version is not None)

    @app.route("/models/retrain", methods=["POST"])
    def retrain():
        """Retrain all six models on the dataset; activate the best one or the one requested."""
        summary, insights, fitted = build(with_cv=True)
        want = request.form.get("model")
        if want in fitted:
            for r in summary["results"]:
                r["selected"] = r["model"] == want
            summary["selected_model"] = want
        name = summary["selected_model"]
        db.save_model(name, dump_model(fitted[name], name), summary, insights)
        current_predictor()
        flash(f"Models retrained. Active model: {name}.", "success")
        return redirect(url_for("models", model=name))

    @app.route("/models/reset", methods=["POST"])
    def reset_models():
        db.reset_models(bundled.metrics)
        current_predictor()
        flash(f"Restored the bundled model ({bundled.model_name}).", "info")
        return redirect(url_for("models"))

    # ---------------------------------------------------------------- JSON API
    @app.route("/api")
    def api_docs():
        return render_template("api.html", features=FEATURES, example=dict(zip(FEATURES, EXAMPLES["malignant"])))

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        """Predict one case (JSON object) or many (JSON list); nothing is saved."""
        predictor = current_predictor()
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify(error="Send a JSON object with the ten measurements, or a list of objects."), 400
        cases = payload if isinstance(payload, list) else [payload]
        if not cases or len(cases) > MAX_BATCH_ROWS or not all(isinstance(c, dict) for c in cases):
            return jsonify(error=f"Send 1-{MAX_BATCH_ROWS} JSON objects."), 400
        out = []
        for c in cases:
            norm = {FEATURE_KEYS.get(_words(k), k): v for k, v in c.items()}
            clean, errs = predictor.validate({f: norm.get(f, "") for f in predictor.features})
            if errs:
                out.append({"errors": errs})
                continue
            r = predictor.predict(clean)
            ex = predictor.explain(clean)
            out.append({"result": r["label"], "probability_malignant": r["probability"],
                        "confidence": r["confidence"], "model": r["model"],
                        "out_of_range": predictor.out_of_range(clean),
                        "top_factors": [{"feature": i["feature"], "contribution": i["contribution"]}
                                        for i in ex["items"][:3]]})
        return jsonify(out if isinstance(payload, list) else out[0])

    @app.route("/api/stats")
    def api_stats():
        s = db.stats()
        return jsonify({**s, "model": current_predictor().model_name})

    @app.errorhandler(403)
    def forbidden(_e):
        return render_template("error.html", code=403, message="You do not have permission."), 403

    @app.errorhandler(404)
    def not_found(_e):
        if request.path.startswith("/api/"):
            return jsonify(error="Not found"), 404
        return render_template("error.html", code=404, message="Page not found."), 404

    @app.errorhandler(413)
    def too_large(_e):
        return render_template("error.html", code=413, message="File is larger than 10 MB."), 413

    return app


if __name__ == "__main__":
    create_app().run(debug=False, host="127.0.0.1", port=5000)
