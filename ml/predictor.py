"""Loads the saved model and turns raw form values into a diagnosis."""
import json
import os

import joblib
import numpy as np

from .insights import class_profile, load_model
from .train import FEATURES, METRICS_PATH, MODEL_PATH, train_and_select


class Predictor:
    def __init__(self, model_path=MODEL_PATH, bundle=None, metrics=None, version=None):
        if bundle is None:
            if not os.path.exists(model_path):
                train_and_select()
            bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.model_name = bundle["model_name"]
        if metrics is None:
            with open(METRICS_PATH, encoding="utf-8") as fh:
                metrics = json.load(fh)
        self.metrics = metrics
        self.ranges = self.metrics["feature_ranges"]
        self.version = version  # id of the stored model in the database, None for the bundled file
        self.profile = class_profile()

    @classmethod
    def from_blob(cls, blob, metrics, version):
        return cls(bundle=load_model(blob), metrics=metrics, version=version)

    def probabilities(self, rows):
        """P(malignant) for many cases at once (rows: list of feature lists)."""
        return self.model.predict_proba(np.asarray(rows, dtype=float))[:, 1]

    def explain(self, clean):
        """How much each measurement pushes the result towards malignant.

        For every feature, the value is replaced by the average benign value and the model is asked again;
        the drop in P(malignant) is that feature's contribution (positive = pushes towards malignant).
        """
        base = float(self.probabilities([clean])[0])
        variants = []
        for i, f in enumerate(self.features):
            row = list(clean)
            row[i] = self.profile[f]["benign_mean"]
            variants.append(row)
        alt = self.probabilities(variants)
        out = []
        for i, f in enumerate(self.features):
            p = self.profile[f]
            z = (clean[i] - p["benign_mean"]) / p["benign_std"] if p["benign_std"] else 0.0
            nearer = "malignant" if abs(clean[i] - p["malignant_mean"]) < abs(clean[i] - p["benign_mean"]) else "benign"
            out.append({"feature": f, "value": clean[i], "contribution": round(base - float(alt[i]), 4),
                        "benign_mean": round(p["benign_mean"], 4), "malignant_mean": round(p["malignant_mean"], 4),
                        "z_benign": round(z, 2), "nearer": nearer})
        out.sort(key=lambda r: -abs(r["contribution"]))
        return {"base": base, "items": out}

    @staticmethod
    def label_for(prob_malignant):
        label = "Malignant" if prob_malignant >= 0.5 else "Benign"
        if prob_malignant >= 0.8 or prob_malignant <= 0.2:
            confidence = "High"
        elif prob_malignant >= 0.65 or prob_malignant <= 0.35:
            confidence = "Moderate"
        else:
            confidence = "Low"
        return label, confidence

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
        label, confidence = self.label_for(prob_malignant)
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
