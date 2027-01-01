
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from hybrid_detector import predict_traffic

# Load dataset
df = pd.read_csv("processed/cleaned_dataset.csv")

# Separate traffic groups
unknown_types = ["MITM", "Fingerprinting"]

normal_df = df[df["Attack_type"] == "Normal"].copy()
known_df = df[
    (~df["Attack_type"].isin(unknown_types)) &
    (df["Attack_type"] != "Normal")
].copy()

unknown_df = df[
    df["Attack_type"].isin(unknown_types)
].copy()

# Evaluate all groups
test_df = pd.concat(
    [normal_df, known_df, unknown_df]
).reset_index(drop=True)

print("Evaluating hybrid detector...")
predictions = predict_traffic(test_df)

test_df["SVM_prediction"] = predictions["svm_prediction"]
test_df["Anomaly"] = predictions["is_anomaly"]
test_df["Final_status"] = predictions["final_status"]

# 1. Normal false-positive rate
normal_results = test_df[
    test_df["Attack_type"] == "Normal"
]

normal_fp = (
    normal_results["Anomaly"].sum() /
    len(normal_results)
) * 100

# 2. Unknown attack detection
unknown_results = test_df[
    test_df["Attack_type"].isin(unknown_types)
]

unknown_detection = (
    unknown_results["Anomaly"].sum() /
    len(unknown_results)
) * 100

# 3. Known attack classification
known_results = test_df[
    ~test_df["Attack_type"].isin(unknown_types)
]

known_accuracy = accuracy_score(
    known_results["Attack_type"],
    known_results["SVM_prediction"]
)

known_f1 = f1_score(
    known_results["Attack_type"],
    known_results["SVM_prediction"],
    average="macro"
)

# Results
print("\n===== HYBRID EVALUATION =====")

print(f"Normal false-positive rate: {normal_fp:.2f}%")
print(f"Unknown attack detection rate: {unknown_detection:.2f}%")
print(f"Known attack classification accuracy: {known_accuracy * 100:.2f}%")
print(f"Known attack macro F1: {known_f1:.4f}")

print("\n===== KNOWN ATTACK CLASSIFICATION REPORT =====")

print(classification_report(
    known_results["Attack_type"],
    known_results["SVM_prediction"],
    zero_division=0
))

# Save results
test_df.to_csv(
    "processed/full_hybrid_results.csv",
    index=False
)

print("\nSaved: processed/full_hybrid_results.csv")
