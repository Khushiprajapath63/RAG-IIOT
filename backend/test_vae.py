
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# CPU only
DEVICE = torch.device("cpu")

# Load dataset
df = pd.read_csv("processed/cleaned_dataset.csv")

# Load saved features and scaler
with open("models/vae_features.pkl", "rb") as f:
    features = pickle.load(f)

with open("models/vae_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

threshold = float(np.load("models/evt_threshold.npy"))

# Define VAE architecture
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

    def forward(self, x):
        encoded = self.encoder(x)
        mu = self.mean(encoded)
        log_var = self.log_var(encoded)
        std = torch.exp(0.5 * log_var)
        z = mu + torch.randn_like(std) * std
        return self.decoder(z), mu, log_var

# Load model
checkpoint = torch.load(
    "models/vae_model.pth",
    map_location=DEVICE
)

model = VAE(
    checkpoint["input_dim"],
    checkpoint["latent_dim"]
).to(DEVICE)

model.load_state_dict(checkpoint["state_dict"])
model.eval()

# Select normal and unseen attack samples
test_types = ["Normal", "MITM", "Fingerprinting"]
test_df = df[df["Attack_type"].isin(test_types)].copy()

X = test_df[features].values.astype(np.float32)
X = scaler.transform(X).astype(np.float32)

# Calculate reconstruction errors
tensor = torch.tensor(X)

with torch.no_grad():
    # Use the latent mean for deterministic evaluation
    encoded = model.encoder(tensor)
    mu = model.mean(encoded)
    reconstructed = model.decoder(mu)

    errors = torch.mean(
        (tensor - reconstructed) ** 2,
        dim=1
    ).numpy()

# Predict anomalies
predictions = errors > threshold

test_df["Reconstruction_error"] = errors
test_df["VAE_prediction"] = np.where(
    predictions, "Anomaly", "Normal"
)

# Print results
print("\n===== VAE + EVT TEST RESULTS =====")

for attack in test_types:
    subset = test_df[test_df["Attack_type"] == attack]

    detected = (
        subset["VAE_prediction"] == "Anomaly"
    ).sum()

    total = len(subset)
    rate = detected / total * 100 if total else 0

    print(f"\n{attack}")
    print(f"Total samples: {total}")
    print(f"Detected as anomaly: {detected}")
    print(f"Detection rate: {rate:.2f}%")

# Save detailed results
test_df.to_csv(
    "processed/vae_test_results.csv",
    index=False
)

print("\nResults saved to processed/vae_test_results.csv")
