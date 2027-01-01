
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

print("Evaluating VAE Experiment 2...")

# ==========================================
# 1. LOAD DATA AND PREPROCESSING OBJECTS
# ==========================================

df = pd.read_csv(
    "processed/cleaned_dataset.csv",
    low_memory=False
)

features = joblib.load("models/vae_v2_features.pkl")
log_features = joblib.load("models/vae_v2_log_features.pkl")
scaler = joblib.load("models/vae_v2_scaler.pkl")

threshold = float(
    np.load("models/evt_v2_threshold.npy")
)

unknown_types = ["MITM", "Fingerprinting"]

unknown_df = df[
    df["Attack_type"].isin(unknown_types)
].copy()

X_unknown = unknown_df[features].copy()

print("Unknown attack samples:", len(X_unknown))
print("Features:", len(features))

# ==========================================
# 2. APPLY TRAINING PREPROCESSING
# ==========================================

for col in log_features:

    if (X_unknown[col] < 0).any():
        raise ValueError(
            f"Negative values found in {col}. "
            "Cannot apply log1p safely."
        )

    X_unknown[col] = np.log1p(X_unknown[col])

X_unknown = scaler.transform(X_unknown)

# ==========================================
# 3. DEFINE VAE ARCHITECTURE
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
        log_var = self.log_var(hidden)

        reconstructed = self.decoder(mean)

        return reconstructed


# ==========================================
# 4. LOAD TRAINED VAE CHECKPOINT
# ==========================================

device = torch.device("cpu")

checkpoint = torch.load(
    "models/vae_v2_model.pth",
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

print("VAE V2 model loaded successfully.")

# ==========================================
# 5. CALCULATE RECONSTRUCTION ERRORS
# ==========================================

def calculate_errors(X):

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).to(device)

    errors_list = []

    with torch.no_grad():

        batch_size = 512

        for start in range(0, len(X_tensor), batch_size):

            batch = X_tensor[
                start:start + batch_size
            ]

            reconstructed = model(batch)

            errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=1
            )

            errors_list.extend(
                errors.cpu().numpy()
            )

    return np.array(errors_list)


# ==========================================
# 6. EVALUATE UNKNOWN ATTACKS
# ==========================================

unknown_errors = calculate_errors(X_unknown)

unknown_df["reconstruction_error"] = unknown_errors

unknown_df["detected"] = (
    unknown_errors > threshold
)

# ==========================================
# 7. EVALUATE INDEPENDENT NORMAL TEST
# ==========================================

normal_errors = np.load(
    "processed/vae_v2_normal_test_errors.npy"
)

normal_fpr = (
    np.mean(normal_errors > threshold) * 100
)

# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\n========== VAE V2 EVALUATION ==========")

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
        if total > 0 else 0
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

print("\nVAE Experiment 2 evaluation completed!")
