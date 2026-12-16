"""
Model insights: ROC curves, confusion matrices and feature importance for every candidate model,
plus helpers to retrain and serialise a model so the web app can store it in the database.

Run:  python -m ml.insights      (rewrites ml/insights.json for the bundled model)
"""
import io
import json
import os
import time

import joblib
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from .train import BASE_DIR, FEATURES, RANDOM_STATE, candidate_models, evaluate, load_data

INSIGHTS_PATH = os.path.join(BASE_DIR, "insights.json")


def _thin(fpr, tpr, n=40):
    """Keep at most n points of a ROC curve (enough to draw it)."""
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(n, len(fpr))).round().astype(int))
    return [[round(float(fpr[i]), 4), round(float(tpr[i]), 4)] for i in idx]


def split():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    return X, y, X_train, X_test, y_train, y_test


def build(with_cv=True):
    """Train every candidate model; return (metrics summary, insights, fitted models)."""
    X, y, X_train, X_test, y_train, y_test = split()
    results, fitted, curves = [], {}, {}
    for name, model in candidate_models().items():
        if with_cv:
            res = evaluate(name, model, X_train, X_test, y_train, y_test, X, y)
        else:
            model.fit(X_train, y_train)
            res = {"model": name}
        fitted[name] = model
        prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        imp = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE,
                                     scoring="roc_auc")
        curves[name] = {"roc": _thin(fpr, tpr),
                        "importance": {f: round(float(v), 4) for f, v in zip(FEATURES, imp.importances_mean)}}
        results.append(res)
    best = max(results, key=lambda r: (r.get("f1", 0), r.get("recall", 0), r.get("roc_auc", 0)))
    for r in results:
        r["selected"] = r["model"] == best["model"]
    summary = {
        "dataset": "Wisconsin Diagnostic Breast Cancer (scikit-learn bundled copy)",
        "n_samples": int(len(y)), "n_features": len(FEATURES),
        "n_malignant": int(y.sum()), "n_benign": int(len(y) - y.sum()),
        "train_size": int(len(y_train)), "test_size": int(len(y_test)),
        "features": FEATURES, "selected_model": best["model"],
        "feature_ranges": {f: [round(float(X[:, i].min()), 4), round(float(X[:, i].max()), 4)]
                           for i, f in enumerate(FEATURES)},
        "results": results, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return summary, {"models": curves}, fitted


def class_profile():
    """Mean and standard deviation of each feature for benign and malignant cases."""
    X, y = load_data()
    out = {}
    for i, f in enumerate(FEATURES):
        b, m = X[y == 0, i], X[y == 1, i]
        out[f] = {"benign_mean": float(b.mean()), "benign_std": float(b.std()),
                  "malignant_mean": float(m.mean()), "malignant_std": float(m.std())}
    return out


def dump_model(model, name):
    buf = io.BytesIO()
    joblib.dump({"model": model, "features": FEATURES, "model_name": name}, buf)
    return buf.getvalue()


def load_model(blob):
    return joblib.load(io.BytesIO(blob))


if __name__ == "__main__":
    _, insights, _ = build(with_cv=False)
    with open(INSIGHTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(insights, fh, indent=1)
    print(f"Saved {INSIGHTS_PATH}")
