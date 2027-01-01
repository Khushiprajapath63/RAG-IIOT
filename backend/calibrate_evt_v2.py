import numpy as np
from scipy.stats import genpareto

print("Calibrating EVT for VAE Experiment 2...")

errors = np.load("processed/vae_v2_cal_errors.npy")
errors = errors[np.isfinite(errors)]

# Fit Generalized Pareto Distribution to the upper tail
percentile = 95
target_probability = 0.025

u = np.quantile(errors, percentile / 100)
excess = errors[errors > u] - u

shape, loc, scale = genpareto.fit(excess, floc=0)

threshold = u + genpareto.ppf(
    1 - target_probability,
    shape,
    loc=0,
    scale=scale
)

np.save("models/evt_v2_threshold.npy", threshold)

print("\n===== VAE V2 EVT CALIBRATION =====")
print(f"Calibration samples: {len(errors)}")
print(f"95th percentile: {u:.6f}")
print(f"Shape: {shape:.6f}")
print(f"Scale: {scale:.6f}")
print(f"Target tail probability: {target_probability}")
print(f"New EVT threshold: {threshold:.6f}")
print("\nSaved: models/evt_v2_threshold.npy")