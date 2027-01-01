
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

print("Evaluating VAE Experiment 3...")

# ==========================================
# 1. LOAD DATA AND PREPROCESSING
# ==========================================

df = pd.read_csv(
    "processed/cleaned_dataset.csv",
    low_memory=False
)

features = joblib.load(
    "models/vae_v3_features.pkl"
)

log_features = joblib.load(
    "models/vae_v3_log_features.pkl"
)

scaler = joblib.load(
    "models/vae_v3_scaler.pkl"
)

threshold = float(
    np.load("models/evt_v3_threshold.npy")
)

# ==========================================
# 2. PREPARE UNKNOWN ATTACKS
# ==========================================

unknown_types = ["MITM", "Fingerprinting"]

unknown_df = df[
    df["Attack_type"].isin(unknown_types)
].copy()

X_unknown = unknown_df[features].copy()

X_unknown = X_unknown.replace(
    [np.inf, -np.inf], np.nan
).fillna(0)

for col in log_features:

    if (X_unknown[col] < 0).any():
        raise ValueError(
            f"Negative values found in {col}"
        )

    X_unknown[col] = np.log1p(
        X_unknown[col]
    )

X_unknown = scaler.transform(X_unknown)

# IMPORTANT: same clipping used during training
X_unknown = np.clip(
    X_unknown, -10, 10
)

# ==========================================
# 3. VAE ARCHITECTURE
# ==========================================

class VAE(nn.Module):

    def __init__(self, input_dim, latent_dim=8):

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

        hidden = self.encoder(x)

        mean = self.mean(hidden)

        log_var = torch.clamp(
            self.log_var(hidden),
            min=-10,
            max=10
        )

        reconstructed = self.decoder(mean)

        return reconstructed, mean, log_var


# ==========================================
# 4. LOAD MODEL
# ==========================================

device = torch.device("cpu")

checkpoint = torch.load(
    "models/vae_v3_model.pth",
    map_location=device,
    weights_only=False
)

model = VAE(
    input_dim=checkpoint["input_dim"],
    latent_dim=checkpoint["latent_dim"]
)

model.load_state_dict(
    checkpoint["state_dict"]
)

model.to(device)
model.eval()

print("VAE V3 model loaded successfully.")

# ==========================================
# 5. RECONSTRUCTION ERRORS
# ==========================================

def calculate_errors(X):

    tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).to(device)

    errors = []

    with torch.no_grad():

        for start in range(0, len(tensor), 512):

            batch = tensor[start:start + 512]

            reconstructed, _, _ = model(batch)

            batch_errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=1
            )

            errors.extend(
                batch_errors.cpu().numpy()
            )

    return np.array(errors)


# ==========================================
# 6. UNKNOWN ATTACK EVALUATION
# ==========================================

unknown_errors = calculate_errors(X_unknown)

unknown_df["reconstruction_error"] = unknown_errors

unknown_df["detected"] = (
    unknown_errors > threshold
)

# ==========================================
# 7. NORMAL TEST EVALUATION
# ==========================================

normal_errors = np.load(
    "processed/vae_v3_normal_test_errors.npy"
)

normal_fpr = (
    np.mean(normal_errors > threshold) * 100
)

# ==========================================
# 8. RESULTS
# ==========================================

print("\n========== VAE V3 EVALUATION ==========")

print(f"EVT Threshold: {threshold:.6f}")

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

    rate = (
        detected / total * 100
        if total else 0
    )

    print(
        f"{attack}: {detected}/{total} "
        f"({rate:.2f}%)"
    )

overall = (
    unknown_df["detected"].mean() * 100
)

print(
    f"\nOverall Unknown Attack Detection: "
    f"{overall:.2f}%"
)

# ==========================================
# 9. ERROR STATISTICS
# ==========================================

print("\n--- RECONSTRUCTION ERROR STATISTICS ---")

print(
    f"Normal median error: "
    f"{np.median(normal_errors):.6f}"
)

print(
    f"Unknown attack median error: "
    f"{np.median(unknown_errors):.6f}"
)

print("\nVAE Experiment 3 evaluation completed!")
