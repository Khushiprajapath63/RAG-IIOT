
import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cpu")
BATCH_SIZE = 256
EPOCHS = 30
LATENT_DIM = 8

os.makedirs("models", exist_ok=True)
os.makedirs("processed", exist_ok=True)

# Load normal traffic
df = pd.read_csv(
    "processed/cleaned_dataset.csv",
    low_memory=False
)

normal_df = df[df["Attack_type"] == "Normal"].copy()

features = [
    col for col in normal_df.columns
    if col not in ["Attack_label", "Attack_type"]
]

# Exclude flow identifier
if "udp.stream" in features:
    features.remove("udp.stream")

# Selected non-negative skewed features
log_features = [
    "icmp.transmit_timestamp",
    "http.content_length",
    "tcp.len",
    "tcp.seq",
    "tcp.ack",
    "tcp.ack_raw",
    "udp.time_delta",
    "udp.port",
    "dns.qry.qu",
    "dns.retransmission",
    "dns.qry.name"
]

log_features = [
    col for col in log_features
    if col in features
]

X = normal_df[features].values.astype(np.float64)

# Split: 60% training, 20% calibration, 20% testing
X_train, X_temp = train_test_split(
    X, test_size=0.4, random_state=42
)

X_cal, X_test = train_test_split(
    X_temp, test_size=0.5, random_state=42
)

# Fit transformations on training data only
train_df = pd.DataFrame(X_train, columns=features)
cal_df = pd.DataFrame(X_cal, columns=features)
test_df = pd.DataFrame(X_test, columns=features)

for col in log_features:
    if (train_df[col] < 0).any():
        raise ValueError(f"Negative values found in {col}")

    train_df[col] = np.log1p(train_df[col])
    cal_df[col] = np.log1p(cal_df[col])
    test_df[col] = np.log1p(test_df[col])

# Robust scaling
scaler = RobustScaler()

X_train = scaler.fit_transform(train_df).astype(np.float32)
X_cal = scaler.transform(cal_df).astype(np.float32)
X_test = scaler.transform(test_df).astype(np.float32)

train_tensor = torch.tensor(X_train)
cal_tensor = torch.tensor(X_cal)
test_tensor = torch.tensor(X_test)

train_loader = DataLoader(
    TensorDataset(train_tensor),
    batch_size=BATCH_SIZE,
    shuffle=True
)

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

    def forward(self, x):
        encoded = self.encoder(x)
        mu = self.mean(encoded)
        log_var = self.log_var(encoded)

        std = torch.exp(0.5 * log_var)
        z = mu + torch.randn_like(std) * std

        reconstructed = self.decoder(z)

        return reconstructed, mu, log_var

def vae_loss(reconstructed, original, mu, log_var):
    reconstruction = nn.functional.mse_loss(
        reconstructed, original, reduction="sum"
    )

    kl = -0.5 * torch.sum(
        1 + log_var - mu.pow(2) - log_var.exp()
    )

    return reconstruction + kl

# Train model
model = VAE(X_train.shape[1], LATENT_DIM).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

print("Training VAE Experiment 2...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for (batch,) in train_loader:
        optimizer.zero_grad()

        reconstructed, mu, log_var = model(batch)
        loss = vae_loss(reconstructed, batch, mu, log_var)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1}/{EPOCHS} "
        f"- Loss: {total_loss / len(train_tensor):.4f}"
    )

# Deterministic reconstruction errors
def calculate_errors(tensor):
    model.eval()

    with torch.no_grad():
        encoded = model.encoder(tensor)
        mu = model.mean(encoded)
        reconstructed = model.decoder(mu)

        return torch.mean(
            (tensor - reconstructed) ** 2,
            dim=1
        ).numpy()

cal_errors = calculate_errors(cal_tensor)
test_errors = calculate_errors(test_tensor)

# Save experiment separately
torch.save({
    "state_dict": model.state_dict(),
    "input_dim": X_train.shape[1],
    "latent_dim": LATENT_DIM
}, "models/vae_v2_model.pth")

with open("models/vae_v2_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("models/vae_v2_features.pkl", "wb") as f:
    pickle.dump(features, f)

with open("models/vae_v2_log_features.pkl", "wb") as f:
    pickle.dump(log_features, f)

np.save("processed/vae_v2_cal_errors.npy", cal_errors)
np.save("processed/vae_v2_normal_test_errors.npy", test_errors)

print("\nVAE Experiment 2 completed!")
print("Training:", len(X_train))
print("Calibration:", len(X_cal))
print("Testing:", len(X_test))
print("Features:", len(features))
print("Log-transformed features:", log_features)
print("Model saved: models/vae_v2_model.pth")
