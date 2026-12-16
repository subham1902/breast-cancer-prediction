"""Loads the saved model and turns raw form values into a diagnosis."""
import json
import os

import joblib
import numpy as np

from .train import FEATURES, METRICS_PATH, MODEL_PATH, train_and_select


class Predictor:
    def __init__(self, model_path=MODEL_PATH):
        if not os.path.exists(model_path):
            train_and_select()
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.model_name = bundle["model_name"]
        with open(METRICS_PATH, encoding="utf-8") as fh:
            self.metrics = json.load(fh)
        self.ranges = self.metrics["feature_ranges"]

    def validate(self, values):
        """Return (clean_values, errors). Values must be numeric and positive."""
        clean, errors = [], []
        for f in self.features:
            raw = values.get(f, "")
            try:
                v = float(raw)
            except (TypeError, ValueError):
                errors.append(f"'{f}' must be a number.")
                continue
            if v < 0:
                errors.append(f"'{f}' cannot be negative.")
                continue
            clean.append(v)
        return clean, errors

    def out_of_range(self, clean):
        """Features outside the range seen in training (prediction less reliable)."""
        warn = []
        for f, v in zip(self.features, clean):
            lo, hi = self.ranges[f]
            if v < lo or v > hi:
                warn.append(f)
        return warn

    def predict(self, clean):
        x = np.array(clean, dtype=float).reshape(1, -1)
        prob_malignant = float(self.model.predict_proba(x)[0, 1])
        label = "Malignant" if prob_malignant >= 0.5 else "Benign"
        if prob_malignant >= 0.8 or prob_malignant <= 0.2:
            confidence = "High"
        elif prob_malignant >= 0.65 or prob_malignant <= 0.35:
            confidence = "Moderate"
        else:
            confidence = "Low"
        return {"label": label, "probability": round(prob_malignant, 4),
                "confidence": confidence, "model": self.model_name}


FEATURE_HELP = {
    "mean radius": "Mean distance from centre to points on the perimeter",
    "mean texture": "Standard deviation of grey-scale values",
    "mean perimeter": "Mean size of the core tumour perimeter",
    "mean area": "Mean area of the cell nuclei",
    "mean smoothness": "Local variation in radius lengths",
    "mean compactness": "perimeter^2 / area - 1.0",
    "mean concavity": "Severity of concave portions of the contour",
    "mean concave points": "Number of concave portions of the contour",
    "mean symmetry": "Symmetry of the cell nuclei",
    "mean fractal dimension": "Coastline approximation - 1",
}
assert set(FEATURE_HELP) == set(FEATURES)
