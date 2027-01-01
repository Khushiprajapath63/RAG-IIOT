import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from capture_features import FEATURES
from capture_hybrid import UNKNOWN_LABEL, CaptureHybrid


class Fixed:
    def __init__(self, answers):
        self.answers = np.array(answers)

    def predict(self, _):
        return self.answers

    is_anomaly = predict


def test_final_status_for_every_combination():
    cases = [  # SVM, normal VAE fires, known VAE fires, expected
        ("Normal", False, False, "Normal"),
        ("Normal", False, True, "Normal"),
        ("Normal", True, False, UNKNOWN_LABEL),
        ("Scan", False, False, "Scan"),
        ("Scan", True, False, "Scan"),
        ("Scan", True, True, UNKNOWN_LABEL),
        ("Scan", False, True, UNKNOWN_LABEL),
    ]
    svm, anomaly, unfamiliar, expected = zip(*cases)
    table = pd.DataFrame(0, index=range(len(cases)), columns=FEATURES)
    model = CaptureHybrid(Fixed(svm), Fixed(anomaly), Fixed(unfamiliar))
    assert list(model.predict(table)["final_status"]) == list(expected)
