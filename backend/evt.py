"""Peaks-over-threshold EVT calibration shared by every VAE experiment."""
import numpy as np
from scipy.stats import genpareto


def evt_threshold(errors, target_fpr=0.025, tail_start=0.95):
    """Return the error threshold that `target_fpr` of ALL normal traffic exceeds.

    The Pareto distribution is fitted only to the top (1 - tail_start) of the
    errors, so its probabilities are conditional on already being in that tail:

        P(error > t) = P(error > u) * P(error > t | error > u)

    The overall target must therefore be divided by the tail fraction. Passing
    target_fpr straight to ppf() gives a real FPR of 0.05 * 0.025 = 0.125%.
    """
    errors = np.asarray(errors, dtype=float)
    errors = errors[np.isfinite(errors)]

    u = np.quantile(errors, tail_start)
    excess = errors[errors > u] - u
    if len(excess) < 10:
        raise ValueError("Too few distinct tail errors to fit EVT")

    tail_fraction = len(excess) / len(errors)
    if not 0 < target_fpr <= 1 - tail_start:
        raise ValueError(
            f"target_fpr must be in (0, {1 - tail_start:.4f}]; "
            "lower tail_start to allow a larger one"
        )

    shape, _, scale = genpareto.fit(excess, floc=0)
    if tail_fraction < 0.8 * target_fpr:
        raise ValueError(
            f"Tied errors leave only {tail_fraction:.4f} above the tail start, "
            f"too few for target_fpr={target_fpr}; lower tail_start"
        )
    # Rounding can leave the tail slightly smaller than the target; the
    # threshold is then u itself.
    p_tail = min(1, target_fpr / tail_fraction)
    return float(u + genpareto.ppf(1 - p_tail, shape, loc=0, scale=scale))
