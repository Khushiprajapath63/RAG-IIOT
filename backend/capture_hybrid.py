"""The full detector for packet captures: SVM for known attacks, two VAE + EVT
models for unknown ones. Train it with train_capture_hybrid.py and use it with
scan_capture.py.
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from capture_features import FEATURES
from vae_detector import VAEDetector

UNKNOWN_LABEL = "Potential Unknown Attack"


def train_svm(table, per_attack=2000, seed=0):
    """Fit on up to `per_attack` rows per attack and on all normal rows.

    Normal traffic gets more rows because it covers many different devices, and
    every variety that is missing here comes back as false alarms.
    """
    rows = table.sample(frac=1, random_state=seed)
    is_normal = rows["label"] == "Normal"
    rows = pd.concat([rows[is_normal],
                      rows[~is_normal].groupby("label").head(per_attack)])
    return Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=100, gamma=0.1, cache_size=1000)),
    ]).fit(rows[FEATURES], rows["label"])


class CaptureHybrid:
    def __init__(self, svm, normal_vae, known_vae):
        self.svm, self.normal_vae, self.known_vae = svm, normal_vae, known_vae

    def predict(self, table):
        svm = self.svm.predict(table[FEATURES])
        anomaly = self.normal_vae.is_anomaly(table)
        unfamiliar = self.known_vae.is_anomaly(table)
        # Same rule as hybrid_detector.py: either model can raise the alarm, and
        # the SVM's attack name is only kept for traffic it was trained on.
        alarm = (svm != "Normal") | anomaly
        unknown = alarm & (unfamiliar | (svm == "Normal"))
        return pd.DataFrame({
            "svm_prediction": svm, "is_anomaly": anomaly, "is_unfamiliar": unfamiliar,
            "final_status": np.where(unknown, UNKNOWN_LABEL, svm),
        }, index=table.index)

    def save(self, path):
        # Replace the old model only once the new one is complete, so that an
        # interrupted save cannot leave a broken file behind.
        unfinished = f"{path}.tmp"
        joblib.dump({"svm": self.svm, "normal": self.normal_vae.to_dict(),
                     "known": self.known_vae.to_dict()}, unfinished)
        os.replace(unfinished, path)

    @classmethod
    def load(cls, path):
        """Only load files you trained yourself: joblib files can run code."""
        saved = joblib.load(path)
        return cls(saved["svm"], VAEDetector.from_dict(saved["normal"]),
                   VAEDetector.from_dict(saved["known"]))
