"""Train and test the SVM + VAE + EVT hybrid on the original packet captures.

MITM and Fingerprinting are never used for training or for the thresholds.
Every packet of an attack capture carries the name of that attack, including
the background traffic in it, because the dataset labels whole captures.

Rare protocols are oversampled, so a plain average counts them more than real
traffic does. "sample" results are plain averages over the sampled packets.
"packet_mix" results weight every row by the number of packets it stands for.

Usage: python train_capture_hybrid.py [folder with "Attack traffic" and "Normal traffic"]
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from capture_hybrid import UNKNOWN_LABEL, CaptureHybrid, train_svm
from train_capture_vae import fit, load_all


def train(data):
    known = data[data["kind"] != "unknown"]
    print("Training SVM...")
    svm = train_svm(known[known["split"] == "train"])
    print("Training normal detector...")
    # Stricter than in train_capture_vae.py, because the SVM raises alarms too
    normal_vae = fit(known[known["kind"] == "normal"], weight_features=True, target_fpr=0.002)
    print("Training known-traffic detector...")
    known_vae = fit(known, weight_features=False, target_fpr=0.04)
    return CaptureHybrid(svm, normal_vae, known_vae)


def measure(result, weights):
    """Return the target metrics, counting each row `weights` times."""
    known = (result["kind"] != "unknown").to_numpy()
    truth, svm = result["label"][known], result["svm_prediction"][known]

    def share(name, column):
        rows = result["label"].str.startswith(name).to_numpy()
        if not rows.any():
            return np.nan  # that capture is not in the folder
        return np.average(result[column][rows], weights=weights[rows])

    return pd.Series({
        "SVM accuracy": accuracy_score(truth, svm, sample_weight=weights[known]),
        "SVM macro F1": f1_score(truth, svm, average="macro", sample_weight=weights[known]),
        "Normal false alarms": share("Normal", "alarm"),
        "MITM labelled unknown": share("MITM", "unknown"),
        "Fingerprinting labelled unknown": share("OS Fingerprinting", "unknown"),
    })


def main():
    data = load_all()
    data["label"] = np.where(data["kind"] == "normal", "Normal", data["capture"])
    model = train(data)
    os.makedirs("models", exist_ok=True)
    model.save("models/capture_hybrid.pkl")

    test = data[(data["kind"] == "unknown") | (data["split"] == "test")]
    result = pd.concat([test[["kind", "label", "capture", "weight"]], model.predict(test)], axis=1)
    result["alarm"] = result["final_status"] != "Normal"
    result["unknown"] = result["final_status"] == UNKNOWN_LABEL
    result["named_correctly"] = result["final_status"] == result["label"]

    known = result[result["kind"] != "unknown"]
    print("\n===== SVM ON UNSEEN PACKETS (sample) =====")
    print(classification_report(known["label"], known["svm_prediction"], digits=3))
    print("===== HYBRID ON UNSEEN PACKETS, % (sample) =====")
    by_label = result.groupby(["kind", "label"])
    print((by_label[["alarm", "named_correctly", "unknown"]].mean() * 100).round(2)
          .assign(packets=by_label.size()).to_string())
    print("\nFalse alarms per normal capture, %")
    print(pd.DataFrame({
        capture: {"sample": rows["alarm"].mean() * 100,
                  "packet_mix": np.average(rows["alarm"], weights=rows["weight"]) * 100}
        for capture, rows in result[result["kind"] == "normal"].groupby("capture")
    }).T.round(2).to_string())

    targets = pd.DataFrame({
        "sample": measure(result, np.ones(len(result))),
        "packet_mix": measure(result, result["weight"].to_numpy()),
        "": [">=", ">=", "<=", ">=", ">="],
        "target": [0.85, 0.85, 0.01, 0.60, 0.70],
    })
    for column in ("sample", "packet_mix"):
        targets[f"{column}_met"] = np.where(
            targets[""] == ">=", targets[column] >= targets["target"],
            targets[column] <= targets["target"])
    print("\n===== TARGETS =====")
    print(targets.round(4).to_string())


if __name__ == "__main__":
    main()
