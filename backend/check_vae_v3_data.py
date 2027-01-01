
import numpy as np
import pandas as pd
import joblib

print("Checking VAE V3 preprocessing...")

# Load dataset
df = pd.read_csv(
    "processed/cleaned_dataset.csv",
    low_memory=False
)

features = joblib.load(
    "models/vae_v3_features.pkl"
)

normal = df[
    df["Attack_type"] == "Normal"
][features].copy()

normal = normal.replace(
    [np.inf, -np.inf], np.nan
).fillna(0)

# Apply the same log transformation as V3 training
log_features = ["tcp.ack", "tcp.seq"]

for col in log_features:
    if col in normal.columns:
        if (normal[col] < 0).any():
            raise ValueError(f"Negative values in {col}")

        normal[col] = np.log1p(normal[col])

print("\n===== TRANSFORMED FEATURE DIAGNOSTICS =====")

for col in features:
    print(f"\n{col}")
    print("Minimum:", normal[col].min())
    print("Maximum:", normal[col].max())
    print("Median:", normal[col].median())

# Load scaler
scaler = joblib.load(
    "models/vae_v3_scaler.pkl"
)

scaled = scaler.transform(normal)

# Apply training safety clipping
scaled = np.clip(scaled, -10, 10)

print("\n===== SCALED DATA CHECK =====")

print("NaN values:", np.isnan(scaled).sum())
print("Infinite values:", np.isinf(scaled).sum())
print(
    "Maximum absolute value:",
    np.max(np.abs(scaled))
)

print("\nVAE V3 diagnostic completed!")
