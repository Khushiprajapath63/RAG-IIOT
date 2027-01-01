import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from evt import evt_threshold


@pytest.mark.parametrize("target", [0.005, 0.01, 0.025, 0.05])
def test_achieved_fpr_matches_target(target):
    errors = np.random.default_rng(0).lognormal(size=100_000)
    threshold = evt_threshold(errors[:50_000], target)
    assert (errors[50_000:] > threshold).mean() == pytest.approx(target, rel=0.2)


def test_target_larger_than_tail_is_rejected():
    with pytest.raises(ValueError):
        evt_threshold(np.random.default_rng(0).random(1000), target_fpr=0.2)


def test_tail_slightly_smaller_than_target_is_accepted():
    errors = np.random.default_rng(0).lognormal(size=301)
    u = np.quantile(errors, 0.95)
    assert (errors > u).mean() < 0.05
    assert evt_threshold(errors, 0.05) == pytest.approx(u)


def test_heavily_tied_errors_are_rejected():
    errors = np.concatenate([np.zeros(900), np.ones(80), np.linspace(2, 3, 20)])
    with pytest.raises(ValueError, match="Tied"):
        evt_threshold(errors, 0.05)
