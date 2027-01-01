
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split

DEVICE = torch.device("cpu")

# VAE architecture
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

# Load files
df = pd.read_csv("processed/cleaned_dataset.csv", low_memory=False)

with open("models/vae_features.pkl", "rb") as f:
    features = pickle.load(f)

with open("models/vae_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

checkpoint = torch.load(
    "models/vae_model.pth",
    map_location=DEVICE,
    weights_only=False
)

threshold = float(np.load("models/evt_threshold.npy"))

model = VAE(
    checkpoint["input_dim"],
    checkpoint["latent_dim"]
)

model.load_state_dict(checkpoint["state_dict"])
model.eval()

# Recreate the independent normal test split
normal_df = df[df["Attack_type"] == "Normal"].copy()

X_normal = normal_df[features].values.astype(np.float32)

X_train, X_temp = train_test_split(
    X_normal, test_size=0.4, random_state=42
)

X_cal, X_normal_test = train_test_split(
    X_temp, test_size=0.5, random_state=42
)

datasets = {
    "Normal": X_normal_test,
    "MITM": df[df["Attack_type"] == "MITM"][features].values,
    "Fingerprinting": df[
        df["Attack_type"] == "Fingerprinting"
    ][features].values
}

all_feature_errors = {}

print("\n===== VAE RECONSTRUCTION ERROR ANALYSIS =====")
print(f"EVT threshold: {threshold:.6f}")

for name, X in datasets.items():

    X_scaled = scaler.transform(
        X.astype(np.float32)
    ).astype(np.float32)

    tensor = torch.tensor(X_scaled)

    with torch.no_grad():
        encoded = model.encoder(tensor)
        mu = model.mean(encoded)
        reconstructed = model.decoder(mu)

        squared_errors = (
            tensor - reconstructed
        ).numpy() ** 2

    sample_errors = squared_errors.mean(axis=1)

    all_feature_errors[name] = squared_errors.mean(axis=0)

    detected = sample_errors > threshold

    print(f"\n--- {name} ---")
    print("Samples:", len(X))
    print(f"Mean error: {sample_errors.mean():.6f}")
    print(f"Median error: {np.median(sample_errors):.6f}")
    print(f"95th percentile: {np.percentile(sample_errors, 95):.6f}")
    print(f"99th percentile: {np.percentile(sample_errors, 99):.6f}")
    print(f"Detection rate: {detected.mean() * 100:.2f}%")

# Compare average feature errors
comparison = pd.DataFrame(
    all_feature_errors,
    index=features
)

comparison.columns = [
    "Normal",
    "MITM",
    "Fingerprinting"
]

comparison["MITM_vs_Normal"] = (
    comparison["MITM"] - comparison["Normal"]
)

comparison["Fingerprinting_vs_Normal"] = (
    comparison["Fingerprinting"] - comparison["Normal"]
)

comparison.to_csv(
    "processed/vae_feature_error_analysis.csv"
)

for attack in ["MITM", "Fingerprinting"]:
    print(f"\n===== TOP 10 ERROR FEATURES: {attack} =====")

    print(
        comparison[attack]
        .sort_values(ascending=False)
        .head(10)
        .to_string()
    )

print("\nSaved: processed/vae_feature_error_analysis.csv")
