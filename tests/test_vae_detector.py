import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from vae_detector import VAEDetector


@pytest.fixture(scope="module")
def traffic():
    rng = np.random.default_rng(0)
    size = rng.lognormal(5, 1, 6000)
    return pd.DataFrame({
        "size": size, "ack": size * 1000, "port": rng.choice([1883, 50000], 6000),
        "icmp": 0.0,  # never used by normal traffic
    })


@pytest.fixture(scope="module")
def detector(traffic):
    return VAEDetector(traffic.columns, weight_features=True).fit(
        traffic[:3000], traffic[3000:4500], epochs=10)


def test_false_positive_rate_is_near_target(detector, traffic):
    assert detector.is_anomaly(traffic[4500:]).mean() < 0.05


def test_feature_constant_in_training_still_reveals_an_attack(detector, traffic):
    attack = traffic[4500:].assign(icmp=5000.0)
    assert detector.is_anomaly(attack).mean() > 0.99


def test_save_and_load_give_the_same_errors(detector, traffic, tmp_path):
    detector.save(tmp_path / "vae.pth")
    loaded = VAEDetector.load(tmp_path / "vae.pth")
    np.testing.assert_allclose(loaded.errors(traffic), detector.errors(traffic))
    assert loaded.threshold == detector.threshold
