"""Evaluate the hybrid detector only on rows that no model was trained on."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from hybrid_detector import predict_traffic, svm_scaler, vae_bundle
from vae_detector import file_sha256

UNKNOWN = ["MITM", "Fingerprinting"]

DATASET = "processed/cleaned_dataset.csv"

if file_sha256(DATASET) != vae_bundle["dataset_sha256"]:
    raise SystemExit("The dataset changed since training; run train_vae_v4.py again.")

df = pd.read_csv(DATASET, low_memory=False)
known = df[~df["Attack_type"].isin(UNKNOWN)]

# Rebuild the training split of tune_svm.py (same sample, same seed).
# The split is by position, so keeping the original index here selects the same
# rows as tune_svm.py and lets us exclude them from df.
svm_sample = known.groupby("Attack_type").sample(n=4000, random_state=42)
svm_train, _ = train_test_split(
    svm_sample, test_size=0.2, random_state=42, stratify=svm_sample["Attack_type"]
)
# The scaler keeps the mean of the rows the SVM was trained on
if not np.allclose(svm_train[svm_scaler.feature_names_in_].mean(), svm_scaler.mean_):
    raise SystemExit("The SVM was trained on other rows; run tune_svm.py again.")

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

results.to_csv("processed/full_hybrid_results.csv", index=False)
print("\nSaved: processed/full_hybrid_results.csv")
