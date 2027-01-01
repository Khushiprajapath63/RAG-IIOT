"""Evaluate the hybrid detector only on rows that no model was trained on."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from hybrid_detector import predict_traffic, svm, vae_bundle
from train_svm_log import svm_split
from vae_detector import file_sha256

UNKNOWN = ["MITM", "Fingerprinting"]

DATASET = "processed/cleaned_dataset.csv"

if file_sha256(DATASET) != vae_bundle["dataset_sha256"]:
    raise SystemExit("The dataset changed since training; run train_vae_v4.py again.")

df = pd.read_csv(DATASET, low_memory=False)
# Rebuild the SVM's training rows, and check them against the mean that its
# scaler stored, so that they can be excluded too
svm_train, _ = svm_split(df)
svm_input = svm["log"].transform(svm_train[svm.feature_names_in_])
if not np.allclose(svm_input.mean(), svm["scale"].mean_):
    raise SystemExit("The SVM was trained on other rows; run train_svm_log.py again.")

used = set(svm_train.index) | set(vae_bundle["used_rows"])

test_df = df[~df.index.isin(used)].reset_index(drop=True)
results = pd.concat([test_df[["Attack_type"]], predict_traffic(test_df)], axis=1)
results["flagged_unknown"] = results["final_status"] == "Potential Unknown Attack"
results["alarm"] = results["final_status"] != "Normal"
# Rows with every feature at zero carry no information to classify
features = [c for c in df.columns if c not in ("Attack_label", "Attack_type")]
results["blank"] = (test_df[features] == 0).all(axis=1)

print("\n===== HYBRID EVALUATION (unseen rows) =====")
print((results.groupby("Attack_type")[["is_anomaly", "alarm", "flagged_unknown", "blank"]]
       .mean() * 100).round(2).assign(rows=results["Attack_type"].value_counts()))
print("\nis_anomaly: normal-traffic VAE fires | alarm: final status is not Normal")
print("flagged_unknown: final status is Potential Unknown Attack | all in %")

known_rows = results[~results["Attack_type"].isin(UNKNOWN)]
for column in ("svm_prediction", "final_status"):
    print(f"\nKnown traffic, {column}: "
          f"accuracy {accuracy_score(known_rows['Attack_type'], known_rows[column]):.2%}, "
          f"macro F1 {f1_score(known_rows['Attack_type'], known_rows[column], average='macro', labels=sorted(known_rows['Attack_type'].unique())):.4f}")


def rate(attack_type, column):
    return results.loc[results["Attack_type"] == attack_type, column].mean()


truth, predicted = known_rows["Attack_type"], known_rows["svm_prediction"]
targets = pd.DataFrame([
    ("SVM accuracy", accuracy_score(truth, predicted), ">=", 0.85),
    ("SVM macro F1", f1_score(truth, predicted, average="macro"), ">=", 0.85),
    ("Normal false alarms", rate("Normal", "alarm"), "<=", 0.01),
    ("MITM raises an alarm", rate("MITM", "alarm"), ">=", 0.60),
    ("MITM labelled unknown", rate("MITM", "flagged_unknown"), ">=", 0.60),
    ("Fingerprinting raises an alarm", rate("Fingerprinting", "alarm"), ">=", 0.70),
    ("Fingerprinting labelled unknown", rate("Fingerprinting", "flagged_unknown"), ">=", 0.70),
], columns=["metric", "result", "", "target"])
targets["met"] = [
    r >= t if op == ">=" else r <= t
    for r, op, t in targets[["result", "", "target"]].itertuples(index=False)
]
print("\n===== TARGETS =====")
print(targets.round(4).to_string(index=False))

results.to_csv("processed/full_hybrid_results.csv", index=False)
print("\nSaved: processed/full_hybrid_results.csv")
