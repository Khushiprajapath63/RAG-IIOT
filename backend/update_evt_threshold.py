
import numpy as np
from scipy.stats import genpareto

errors = np.load("processed/vae_normal_val_errors.npy")

u = np.quantile(errors, 0.95)
excess = errors[errors > u] - u

shape, loc, scale = genpareto.fit(excess, floc=0)

threshold = u + genpareto.ppf(
    0.975,
    shape,
    loc=0,
    scale=scale
)

np.save("models/evt_threshold.npy", threshold)

print(f"Updated EVT threshold: {threshold:.6f}")
