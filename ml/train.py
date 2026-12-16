"""
Model training and comparison module.

Trains six classification algorithms on the Wisconsin Diagnostic Breast Cancer
dataset (bundled with scikit-learn, so no download is needed), evaluates each on
a held-out test set and with 5-fold cross-validation, selects the best model by
F1-score for the malignant class, and saves it to disk together with the metrics.

Run:  python -m ml.train
"""
import json
import os
import time

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

# The ten "mean" features of the dataset are used so the web form stays usable.
FEATURES = [
    "mean radius", "mean texture", "mean perimeter", "mean area",
    "mean smoothness", "mean compactness", "mean concavity",
    "mean concave points", "mean symmetry", "mean fractal dimension",
]
RANDOM_STATE = 42


def load_data():
    """Return X (10 mean features) and y where 1 = malignant, 0 = benign."""
    data = load_breast_cancer()
    idx = [list(data.feature_names).index(f) for f in FEATURES]
    X = data.data[:, idx]
    y = (data.target == 0).astype(int)  # sklearn uses 0 = malignant
    return X, y


def candidate_models():
    """Each model is wrapped in a pipeline with feature scaling."""
    def pipe(clf):
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    return {
        "Logistic Regression": pipe(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        "K-Nearest Neighbours": pipe(KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": pipe(DecisionTreeClassifier(random_state=RANDOM_STATE)),
        "Random Forest": pipe(RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
        # Probability outputs for SVM via Platt-style calibration (sklearn >= 1.9 recommendation).
        "Support Vector Machine": pipe(CalibratedClassifierCV(SVC(kernel="rbf", random_state=RANDOM_STATE),
                                                              ensemble=False)),
        "Gaussian Naive Bayes": pipe(GaussianNB()),
    }


def evaluate(name, model, X_train, X_test, y_train, y_test, X, y):
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_ms = (time.perf_counter() - start) * 1000 / len(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "cv_accuracy_mean": round(float(np.mean(cv_scores)), 4),
        "cv_accuracy_std": round(float(np.std(cv_scores)), 4),
        "train_time_ms": round(train_ms, 2),
        "predict_time_ms_per_sample": round(predict_ms, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train_and_select():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    results, fitted = [], {}
    for name, model in candidate_models().items():
        res = evaluate(name, model, X_train, X_test, y_train, y_test, X, y)
        results.append(res)
        fitted[name] = model
        print(f"{name:<25} acc={res['accuracy']:.4f} f1={res['f1']:.4f} "
              f"recall={res['recall']:.4f} auc={res['roc_auc']:.4f}")

    # Best = highest F1; ties broken by recall (missing a malignant case is costly).
    best = max(results, key=lambda r: (r["f1"], r["recall"], r["roc_auc"]))
    for r in results:
        r["selected"] = r["model"] == best["model"]

    joblib.dump({"model": fitted[best["model"]], "features": FEATURES,
                 "model_name": best["model"]}, MODEL_PATH)

    summary = {
        "dataset": "Wisconsin Diagnostic Breast Cancer (scikit-learn bundled copy)",
        "n_samples": int(len(y)), "n_features": len(FEATURES),
        "n_malignant": int(y.sum()), "n_benign": int(len(y) - y.sum()),
        "train_size": int(len(y_train)), "test_size": int(len(y_test)),
        "features": FEATURES, "selected_model": best["model"],
        "feature_ranges": {f: [round(float(X[:, i].min()), 4), round(float(X[:, i].max()), 4)]
                           for i, f in enumerate(FEATURES)},
        "results": results,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSelected model: {best['model']}  -> saved to {MODEL_PATH}")
    return summary


if __name__ == "__main__":
    train_and_select()
