
import os
import pickle
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

DEVICE = torch.device("cpu")

# -------------------------------
# VAE architecture
# -------------------------------

class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU()
        )
        self.mean = nn.Linear(64, latent_dim)
        self.log_var = nn.Linear(64, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

# -------------------------------
# Load data and saved models
# -------------------------------

print("Loading dataset and models...")

df = pd.read_csv(
    "processed/cleaned_dataset.csv",
    low_memory=False
)

svm = joblib.load("models/svm_tuned_model.pkl")
svm_scaler = joblib.load("models/svm_tuned_scaler.pkl")

with open("models/vae_scaler.pkl", "rb") as f:
    vae_scaler = pickle.load(f)

with open("models/vae_features.pkl", "rb") as f:
    vae_features = pickle.load(f)

checkpoint = torch.load(
    "models/vae_model.pth",
    map_location=DEVICE,
    weights_only=False
)

vae = VAE(
    checkpoint["input_dim"],
    checkpoint["latent_dim"]
).to(DEVICE)

vae.load_state_dict(checkpoint["state_dict"])
vae.eval()

threshold = float(np.load("models/evt_threshold.npy"))

# -------------------------------
# 1. Independent normal testing
# -------------------------------

print("\n===== NORMAL TRAFFIC TEST =====")

normal_errors = np.load(
    "processed/vae_normal_test_errors.npy"
)

normal_false_positives = np.sum(
    normal_errors > threshold
)

normal_fpr = (
    normal_false_positives / len(normal_errors)
) * 100

print("Normal test samples:", len(normal_errors))
print("False positives:", normal_false_positives)
print(f"Normal false-positive rate: {normal_fpr:.2f}%")

# -------------------------------
# 2. Known attack classification
# -------------------------------

print("\n===== KNOWN ATTACK CLASSIFICATION =====")

unknown_classes = ["MITM", "Fingerprinting"]

known_df = df[
    ~df["Attack_type"].isin(unknown_classes)
].copy()

sample_df = (
    known_df.groupby("Attack_type", group_keys=False)
    .sample(n=4000, random_state=42)
    .reset_index(drop=True)
)

X = sample_df.drop(
    columns=["Attack_label", "Attack_type"]
)
y = sample_df["Attack_type"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_test_scaled = svm_scaler.transform(X_test)

predictions = svm.predict(X_test_scaled)

known_accuracy = accuracy_score(y_test, predictions)
known_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print(f"Known attack accuracy: {known_accuracy * 100:.2f}%")
print(f"Known attack macro F1: {known_f1:.4f}")

print("\nClassification report:")
print(classification_report(y_test, predictions))

# -------------------------------
# 3. Unknown attack detection
# -------------------------------

print("\n===== UNKNOWN ATTACK DETECTION =====")

unknown_df = df[
    df["Attack_type"].isin(unknown_classes)
].copy()

X_unknown = unknown_df[vae_features].astype(np.float32)

X_unknown_scaled = vae_scaler.transform(X_unknown)

tensor = torch.tensor(
    X_unknown_scaled,
    dtype=torch.float32
)

with torch.no_grad():
    encoded = vae.encoder(tensor)
    mu = vae.mean(encoded)
    reconstructed = vae.decoder(mu)

    errors = torch.mean(
        (tensor - reconstructed) ** 2,
        dim=1
    ).numpy()

unknown_df["reconstruction_error"] = errors
unknown_df["detected"] = errors > threshold

for attack in unknown_classes:
    attack_df = unknown_df[
        unknown_df["Attack_type"] == attack
    ]

    detection_rate = (
        attack_df["detected"].mean() * 100
    )

    print(
        f"{attack} detection rate: "
        f"{detection_rate:.2f}% "
        f"({attack_df['detected'].sum()}/{len(attack_df)})"
    )

overall_detection = unknown_df["detected"].mean() * 100

print(
    f"\nOverall unknown attack detection rate: "
    f"{overall_detection:.2f}%"
)

# -------------------------------
# Save results
# -------------------------------

os.makedirs("processed", exist_ok=True)

unknown_df.to_csv(
    "processed/independent_unknown_results.csv",
    index=False
)

summary = pd.DataFrame({
    "Metric": [
        "Normal false-positive rate",
        "Known attack accuracy",
        "Known attack macro F1",
        "Unknown attack detection rate"
    ],
    "Result": [
        f"{normal_fpr:.2f}%",
        f"{known_accuracy * 100:.2f}%",
        f"{known_f1:.4f}",
        f"{overall_detection:.2f}%"
    ]
})

summary.to_csv(
    "processed/independent_evaluation_summary.csv",
    index=False
)

print("\n===== EVALUATION COMPLETED =====")
print(summary.to_string(index=False))
print("\nResults saved in processed/")
