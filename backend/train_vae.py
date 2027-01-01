
import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cpu")
BATCH_SIZE = 256
EPOCHS = 30
LATENT_DIM = 8

os.makedirs("models", exist_ok=True)
os.makedirs("processed", exist_ok=True)

df = pd.read_csv("processed/cleaned_dataset.csv", low_memory=False)

normal_df = df[df["Attack_type"] == "Normal"].copy()

features = [
    c for c in normal_df.columns
    if c not in ["Attack_label", "Attack_type"]
]

X = normal_df[features].values.astype(np.float32)

# 60% training, 40% temporary
X_train, X_temp = train_test_split(
    X, test_size=0.4, random_state=42
)

# Divide remaining 40% equally:
# 20% calibration, 20% independent test
X_cal, X_test = train_test_split(
    X_temp, test_size=0.5, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_cal = scaler.transform(X_cal).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

train_tensor = torch.tensor(X_train)
cal_tensor = torch.tensor(X_cal)
test_tensor = torch.tensor(X_test)

train_loader = DataLoader(
    TensorDataset(train_tensor),
    batch_size=BATCH_SIZE,
    shuffle=True
)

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

def vae_loss(reconstructed, original, mu, log_var):
    reconstruction = nn.functional.mse_loss(
        reconstructed, original, reduction="sum"
    )
    kl = -0.5 * torch.sum(
        1 + log_var - mu.pow(2) - log_var.exp()
    )
    return reconstruction + kl

model = VAE(X_train.shape[1], LATENT_DIM).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("Training VAE on normal traffic...")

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

def reconstruction_errors(model, tensor):
    model.eval()
    with torch.no_grad():
        encoded = model.encoder(tensor)
        mu = model.mean(encoded)
        reconstructed = model.decoder(mu)
        return torch.mean(
            (tensor - reconstructed) ** 2, dim=1
        ).numpy()

cal_errors = reconstruction_errors(model, cal_tensor)
test_errors = reconstruction_errors(model, test_tensor)

torch.save({
    "state_dict": model.state_dict(),
    "input_dim": X_train.shape[1],
    "latent_dim": LATENT_DIM
}, "models/vae_model.pth")

with open("models/vae_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("models/vae_features.pkl", "wb") as f:
    pickle.dump(features, f)

np.save("processed/vae_normal_cal_errors.npy", cal_errors)
np.save("processed/vae_normal_test_errors.npy", test_errors)

print("\nVAE training completed!")
print("Training samples:", len(X_train))
print("Calibration samples:", len(X_cal))
print("Independent normal test samples:", len(X_test))
