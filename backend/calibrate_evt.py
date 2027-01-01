import os
import shutil
import numpy as np
from scipy.stats import genpareto

errors = np.load("processed/vae_normal_cal_errors.npy")
test_errors = np.load("processed/vae_normal_test_errors.npy")

u = np.quantile(errors, 0.95)
excess = errors[errors > u] - u
tail_fraction = len(excess) / len(errors)

shape, _, scale = genpareto.fit(excess, floc=0)

def evt_threshold(target_fpr):
    # convert the overall probability into a probability within the tail
    p_tail = target_fpr / tail_fraction
    return u + genpareto.ppf(1 - p_tail, shape, loc=0, scale=scale)

for target in (0.01, 0.025, 0.05):
    t = evt_threshold(target)
    print(f"target {target:.1%}  threshold {t:.6f}  "
        f"normal test FPR {(test_errors > t).mean():.2%}")

# keep the old threshold so your earlier results stay reproducible
old, backup = "models/evt_threshold.npy", "models/evt_threshold_old.npy"
if os.path.exists(old) and not os.path.exists(backup):
    shutil.copy(old, backup)

np.save(old, evt_threshold(0.025))