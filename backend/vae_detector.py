"""VAE + EVT anomaly detector used by train_vae_v4.py and hybrid_detector.py."""
import hashlib
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from evt import evt_threshold


class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.mean = nn.Linear(hidden_dim, latent_dim)
        self.log_var = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        hidden = self.encoder(x)
        mu = self.mean(hidden)
        log_var = self.log_var(hidden).clamp(-10, 10)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * log_var)
        return self.decoder(z), mu, log_var


class VAEDetector:
    """Learns one kind of traffic and flags rows that do not look like it."""

    def __init__(self, features, weight_features=False):
        self.features = list(features)
        # Divide each feature's error by its usual error on calibration data,
        # so features the VAE never reconstructs well do not hide the others.
        self.weight_features = weight_features

    def _matrix(self, data):
        missing = [f for f in self.features if f not in data.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        x = data[self.features].to_numpy(dtype=np.float64)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        # Raw values span 0 to 4e9. Without the log, a few huge columns
        # decide the scaling and the reconstruction loss.
        return np.log1p(np.clip(x, 0, None))

    def _scale(self, data):
        # Constant-in-training features keep scale 1, so an attack that sets
        # one of them still produces an error. Do not drop those features.
        return np.clip(self.scaler.transform(self._matrix(data)), -10, 10).astype(np.float32)

    def _feature_errors(self, data):
        x = torch.from_numpy(self._scale(data))
        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model.decoder(self.model.mean(self.model.encoder(x)))
        return ((x - reconstructed) ** 2).numpy()

    def fit(self, train, calibration, epochs=40, beta=0.1, target_fpr=0.025, seed=42):
        torch.manual_seed(seed)
        self.scaler = StandardScaler().fit(self._matrix(train))
        x = torch.from_numpy(self._scale(train))
        self.model = VAE(x.shape[1])
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        for epoch in range(epochs):
            self.model.train()
            # KL warm-up and beta < 1 stop the KL term from overpowering the
            # reconstruction term (posterior collapse).
            weight = beta * min(1, (epoch + 1) / 10)
            total = 0.0
            for rows in torch.randperm(len(x)).split(256):
                batch = x[rows]
                reconstructed, mu, log_var = self.model(batch)
                # Both terms are summed over their dimensions, then over rows.
                loss = ((reconstructed - batch) ** 2).sum() - 0.5 * weight * (
                    1 + log_var - mu.pow(2) - log_var.exp()
                ).sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()
            if (epoch + 1) % 5 == 0:
                print(f"  epoch {epoch + 1}/{epochs}  loss {total / len(x):.4f}")

        errors = self._feature_errors(calibration)
        self.weights = (
            1 / (errors.mean(axis=0) + 1e-3) if self.weight_features
            else np.ones(len(self.features))
        )
        self.threshold = evt_threshold((errors * self.weights).mean(axis=1), target_fpr)
        return self

    def errors(self, data):
        return (self._feature_errors(data) * self.weights).mean(axis=1)

    def is_anomaly(self, data):
        return self.errors(data) > self.threshold

    def to_dict(self):
        # Only tensors and plain values, so torch.load(weights_only=True) works
        return {
            "features": self.features, "weight_features": self.weight_features,
            "scaler_mean": torch.from_numpy(self.scaler.mean_),
            "scaler_scale": torch.from_numpy(self.scaler.scale_),
            "weights": torch.from_numpy(np.asarray(self.weights)),
            "threshold": self.threshold, "state_dict": self.model.state_dict(),
        }

    @classmethod
    def from_dict(cls, saved):
        detector = cls(saved["features"], saved["weight_features"])
        detector.scaler = StandardScaler()
        detector.scaler.mean_ = saved["scaler_mean"].numpy()
        detector.scaler.scale_ = saved["scaler_scale"].numpy()
        detector.scaler.n_features_in_ = len(saved["features"])
        detector.weights = saved["weights"].numpy()
        detector.threshold = saved["threshold"]
        detector.model = VAE(len(saved["features"]))
        detector.model.load_state_dict(saved["state_dict"])
        return detector


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def save_bundle(path, normal, known, used_rows, dataset_sha256):
    """Save everything from one training run in one file, replaced atomically."""
    torch.save({
        "normal": normal.to_dict(), "known": known.to_dict(),
        "used_rows": [int(row) for row in used_rows],
        "dataset_sha256": dataset_sha256,
    }, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def load_bundle(path):
    """Return the saved dict with "normal" and "known" as VAEDetectors."""
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    for name in ("normal", "known"):
        bundle[name] = VAEDetector.from_dict(bundle[name])
    return bundle
