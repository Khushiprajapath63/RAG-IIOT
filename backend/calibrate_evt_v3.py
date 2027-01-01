
import numpy as np
from scipy.stats import genpareto

print("Calibrating EVT for VAE Experiment 3...")

# Load calibration errors
errors = np.load(
    "processed/vae_v3_cal_errors.npy"
)

# Calculate 95th percentile
u = np.quantile(errors, 0.95)

# Extract tail excesses
excess = errors[errors > u] - u

# Fit Generalized Pareto Distribution
shape, loc, scale = genpareto.fit(
    excess,
    floc=0
)

# Target tail probability
target_probability = 0.025

# Calculate threshold
threshold = u + genpareto.ppf(
    1 - target_probability,
    shape,
    loc=0,
    scale=scale
)

# Save threshold
np.save(
    "models/evt_v3_threshold.npy",
    threshold
)

print("\n===== VAE V3 EVT CALIBRATION =====")

print("Calibration samples:", len(errors))
print(f"95th percentile: {u:.6f}")
print(f"Shape: {shape:.6f}")
print(f"Scale: {scale:.6f}")
print("Target tail probability:", target_probability)
print(f"New EVT threshold: {threshold:.6f}")

print("\nSaved: models/evt_v3_threshold.npy")
