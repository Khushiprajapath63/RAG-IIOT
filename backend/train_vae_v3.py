
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import joblib

print("Training VAE Experiment 3...")

# ==========================================
# 1. REPRODUCIBILITY
# ==========================================

np.random.seed(42)
torch.manual_seed(42)

device = torch.device("cpu")

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(
    "processed/cleaned_dataset.csv",
    low_memory=False
)

normal_df = df[
    df["Attack_type"] == "Normal"
].copy()

# ==========================================
# 3. FEATURE SELECTION
# ==========================================

excluded = [
    "Attack_label",
    "Attack_type",
    "udp.stream",
    "dns.qry.name",
    "dns.qry.qu",
    "icmp.transmit_timestamp",
    "tcp.ack_raw"
]

candidate_features = [
    col for col in df.columns
    if col not in excluded
    and pd.api.types.is_numeric_dtype(df[col])
]

features = []

for col in candidate_features:

    nonzero_ratio = (
        normal_df[col].fillna(0).ne(0).mean()
    )

    unique_count = normal_df[col].nunique()

    if nonzero_ratio >= 0.02 and unique_count > 1:
        features.append(col)

print("Selected features:", len(features))
print(features)

# ==========================================
# 4. PREPROCESSING
# ==========================================

X = normal_df[features].copy()

X = X.replace(
    [np.inf, -np.inf], np.nan
).fillna(0)

# Log transformation
log_features = ["tcp.ack", "tcp.seq"]

for col in log_features:

    if col in X.columns:

        if (X[col] < 0).any():
            raise ValueError(
                f"Negative values in {col}"
            )

        X[col] = np.log1p(X[col])

# ==========================================
# 5. TRAIN / CALIBRATION / TEST SPLIT
# ==========================================

X_train, X_temp = train_test_split(
    X,
    test_size=0.4,
    random_state=42
)

X_cal, X_test = train_test_split(
    X_temp,
    test_size=0.5,
    random_state=42
)

# ==========================================
# 6. ROBUST SCALING
# ==========================================

scaler = RobustScaler()

X_train = scaler.fit_transform(X_train)
X_cal = scaler.transform(X_cal)
X_test = scaler.transform(X_test)

# Prevent extreme scaled values
X_train = np.clip(X_train, -10, 10)
X_cal = np.clip(X_cal, -10, 10)
X_test = np.clip(X_test, -10, 10)

assert np.isfinite(X_train).all()
assert np.isfinite(X_cal).all()
assert np.isfinite(X_test).all()

# ==========================================
# 7. DATA LOADER
# ==========================================

train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

train_loader = DataLoader(
    TensorDataset(train_tensor),
    batch_size=256,
    shuffle=True
)

# ==========================================
# 8. VAE ARCHITECTURE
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

        # Numerical stability
        log_var = self.log_var(hidden)

        log_var = torch.clamp(
            log_var,
            min=-10,
            max=10
        )

        # Deterministic latent representation
        reconstructed = self.decoder(mean)

        return reconstructed, mean, log_var


# ==========================================
# 9. INITIALIZE MODEL
# ==========================================

model = VAE(
    input_dim=len(features),
    latent_dim=8
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)

# ==========================================
# 10. TRAINING
# ==========================================

epochs = 30

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for (batch,) in train_loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        reconstructed, mean, log_var = model(batch)

        reconstruction_loss = torch.mean(
            (batch - reconstructed) ** 2
        )

        kl_loss = -0.5 * torch.mean(
            torch.sum(
                1 + log_var
                - mean.pow(2)
                - log_var.exp(),
                dim=1
            )
        )

        loss = reconstruction_loss + kl_loss

        if not torch.isfinite(loss):
            raise ValueError(
                f"Non-finite loss detected at epoch {epoch+1}"
            )

        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch+1}/{epochs} - "
        f"Loss: {avg_loss:.6f}"
    )

# ==========================================
# 11. RECONSTRUCTION ERRORS
# ==========================================

def calculate_errors(X):

    tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).to(device)

    model.eval()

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


cal_errors = calculate_errors(X_cal)

test_errors = calculate_errors(X_test)

# ==========================================
# 12. SAVE MODEL AND PREPROCESSING
# ==========================================

torch.save(
    {
        "state_dict": model.state_dict(),
        "input_dim": len(features),
        "latent_dim": 8
    },
    "models/vae_v3_model.pth"
)

joblib.dump(
    scaler,
    "models/vae_v3_scaler.pkl"
)

joblib.dump(
    features,
    "models/vae_v3_features.pkl"
)

joblib.dump(
    log_features,
    "models/vae_v3_log_features.pkl"
)

np.save(
    "processed/vae_v3_cal_errors.npy",
    cal_errors
)

np.save(
    "processed/vae_v3_normal_test_errors.npy",
    test_errors
)

# ==========================================
# 13. COMPLETION
# ==========================================

print("\nVAE Experiment 3 completed!")

print("Training:", len(X_train))
print("Calibration:", len(X_cal))
print("Testing:", len(X_test))
print("Features:", len(features))

print(
    "Final training loss:",
    f"{avg_loss:.6f}"
)

print("Model saved: models/vae_v3_model.pth")
