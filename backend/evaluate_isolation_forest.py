
import numpy as np
import pandas as pd
import joblib

print("Evaluating Isolation Forest...")

# Load dataset
df = pd.read_csv(
    "processed/cleaned_dataset.csv",
    low_memory=False
)

# Load saved artifacts
model = joblib.load(
    "models/isolation_forest_model.pkl"
)

scaler = joblib.load(
    "models/isolation_forest_scaler.pkl"
)

features = joblib.load(
    "models/isolation_forest_features.pkl"
)

threshold = float(
    np.load("processed/isolation_forest_threshold.npy")
)

# Prepare unknown attacks
unknown_types = ["MITM", "Fingerprinting"]

unknown_df = df[
    df["Attack_type"].isin(unknown_types)
].copy()

X_unknown = unknown_df[features].copy()

X_unknown = X_unknown.replace(
    [np.inf, -np.inf], np.nan
).fillna(0)

X_unknown_scaled = scaler.transform(X_unknown)

# Isolation Forest: lower score = more anomalous
unknown_scores = model.decision_function(
    X_unknown_scaled
)

unknown_df["detected"] = (
    unknown_scores < threshold
)

# Normal test results
normal_scores = np.load(
    "processed/isolation_forest_normal_test_scores.npy"
)

normal_fpr = (
    np.mean(normal_scores < threshold) * 100
)

# Results
print("\n===== ISOLATION FOREST EVALUATION =====")

print(f"Threshold: {threshold:.6f}")

print(
    f"Normal False Positive Rate: "
    f"{normal_fpr:.2f}%"
)

print("\n--- UNKNOWN ATTACK DETECTION ---")

for attack in unknown_types:

    attack_df = unknown_df[
        unknown_df["Attack_type"] == attack
    ]

    detected = int(
        attack_df["detected"].sum()
    )

    total = len(attack_df)

    rate = detected / total * 100

    print(
        f"{attack}: {detected}/{total} "
        f"({rate:.2f}%)"
    )

overall = unknown_df["detected"].mean() * 100

print(
    f"\nOverall Unknown Attack Detection: "
    f"{overall:.2f}%"
)

print("\n--- ANOMALY SCORE STATISTICS ---")

print(
    f"Normal median score: "
    f"{np.median(normal_scores):.6f}"
)

print(
    f"Unknown median score: "
    f"{np.median(unknown_scores):.6f}"
)

print("\nIsolation Forest evaluation completed!")
