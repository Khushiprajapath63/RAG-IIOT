"""Train and test the SVM + VAE + EVT hybrid on the original packet captures.

MITM and Fingerprinting are never used for training or for the thresholds.
Every packet of an attack capture carries the name of that attack, including
the background traffic in it, because the dataset labels whole captures.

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


def main():
    data = load_all()
    data["label"] = np.where(data["kind"] == "normal", "Normal", data["capture"])
    model = train(data)
    os.makedirs("models", exist_ok=True)
    model.save("models/capture_hybrid.pkl")

    test = data[(data["kind"] == "unknown") | (data["split"] == "test")]
    result = pd.concat([test[["kind", "label", "capture"]], model.predict(test)], axis=1)
    result["alarm"] = result["final_status"] != "Normal"
    result["unknown"] = result["final_status"] == UNKNOWN_LABEL
    result["named_correctly"] = result["final_status"] == result["label"]

    known = result[result["kind"] != "unknown"]
    print("\n===== SVM ON UNSEEN PACKETS =====")
    print(classification_report(known["label"], known["svm_prediction"], digits=3))
    print("===== HYBRID ON UNSEEN PACKETS, % =====")
    by_label = result.groupby(["kind", "label"])
    print((by_label[["alarm", "named_correctly", "unknown"]].mean() * 100).round(2)
          .assign(packets=by_label.size()).to_string())
    print("\nFalse alarms per normal capture, %")
    print((result[result["kind"] == "normal"].groupby("capture")["alarm"].mean() * 100)
          .round(2).to_string())

    def share(name, column):
        return result.loc[result["label"].str.startswith(name), column].mean()

    targets = pd.DataFrame([
        ("SVM accuracy", accuracy_score(known["label"], known["svm_prediction"]), ">=", 0.85),
        ("SVM macro F1", f1_score(known["label"], known["svm_prediction"], average="macro"), ">=", 0.85),
        ("Normal false alarms", share("Normal", "alarm"), "<=", 0.01),
        ("MITM labelled unknown", share("MITM", "unknown"), ">=", 0.60),
        ("Fingerprinting labelled unknown", share("OS Fingerprinting", "unknown"), ">=", 0.70),
    ], columns=["metric", "result", "", "target"])
    targets["met"] = np.where(targets[""] == ">=", targets["result"] >= targets["target"],
                              targets["result"] <= targets["target"])
    print("\n===== TARGETS =====")
    print(targets.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
