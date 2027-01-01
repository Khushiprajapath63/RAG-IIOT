
import pickle
import numpy as np
import pandas as pd
import torch

from evt import evt_threshold

# Load validation errors
normal_errors = np.load(
    "processed/vae_normal_cal_errors.npy"
)

# Load test results
test_df = pd.read_csv(
    "processed/vae_test_results.csv"
)

# Compare tail probabilities
tail_probabilities = [0.05, 0.025, 0.01, 0.005, 0.001]

print("\n===== EVT THRESHOLD COMPARISON =====")

results = []

for probability in tail_probabilities:
    threshold = evt_threshold(normal_errors, probability)

    predictions = (
        test_df["Reconstruction_error"] > threshold
    )

    row = {"Tail probability": probability,
           "Threshold": threshold}

    for attack in ["Normal", "MITM", "Fingerprinting"]:
        subset = test_df[
            test_df["Attack_type"] == attack
        ]

        detected = (
            subset["Reconstruction_error"] > threshold
        ).sum()

        rate = detected / len(subset) * 100

        row[attack + " detection %"] = rate

    results.append(row)

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

results_df.to_csv(
    "processed/evt_threshold_comparison.csv",
    index=False
)

print("\nSaved: processed/evt_threshold_comparison.csv")
