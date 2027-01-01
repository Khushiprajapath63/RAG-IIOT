import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from train_capture_hybrid import measure


def test_measure_weights_rows_and_allows_missing_captures():
    result = pd.DataFrame({
        "kind": ["normal", "normal", "unknown"],
        "label": ["Normal", "Normal", "MITM"],
        "svm_prediction": ["Normal", "Scan", "Normal"],
        "alarm": [False, True, True], "unknown": [False, False, True],
    })
    metrics = measure(result, np.array([3, 1, 1]))
    assert metrics["SVM accuracy"] == 0.75
    assert metrics["Normal false alarms"] == 0.25
    assert metrics["MITM labelled unknown"] == 1
    assert np.isnan(metrics["Fingerprinting labelled unknown"])
