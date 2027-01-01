
import numpy as np

from evt import evt_threshold

errors = np.load("processed/vae_normal_cal_errors.npy")

threshold = evt_threshold(errors, 0.025)

np.save("models/evt_threshold.npy", threshold)

print(f"Updated EVT threshold: {threshold:.6f}")
