"""Train the two VAE + EVT detectors used by the hybrid detector.

normal detector: trained on Normal only. "Is this an attack at all?"
known detector:  trained on Normal + known attacks. "Is it a kind of traffic
                 the SVM was never taught?"
MITM and Fingerprinting are never used for training or calibration.
"""
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from vae_detector import VAEDetector

UNKNOWN = ["MITM", "Fingerprinting"]
# Per-packet noise and counters, which say nothing about normal behaviour.
NOISE = ["tcp.checksum", "icmp.checksum", "tcp.ack_raw", "icmp.transmit_timestamp"]

df = pd.read_csv("processed/cleaned_dataset.csv", low_memory=False)
os.makedirs("models", exist_ok=True)

features = [
    c for c in df.columns if c not in ("Attack_label", "Attack_type", "udp.stream")
]


def split(rows):
    """60% training, 20% calibration, 20% testing, stratified by traffic type."""
    train, rest = train_test_split(
        rows, test_size=0.4, random_state=42, stratify=rows["Attack_type"])
    calibration, _ = train_test_split(
        rest, test_size=0.5, random_state=42, stratify=rest["Attack_type"])
    return train, calibration


print("Training normal detector...")
train, calibration = split(df[df["Attack_type"] == "Normal"])
used = set(train.index) | set(calibration.index)
VAEDetector([f for f in features if f not in NOISE], weight_features=True).fit(
    train, calibration, epochs=40
).save("models/vae_v4_normal.pth")

print("Training known-traffic detector...")
known = df[~df["Attack_type"].isin(UNKNOWN)]
# The timestamp and checksum columns stay here: whether they are filled at all
# separates ICMP timestamp probes from an ICMP flood.
train, calibration = split(
    known.groupby("Attack_type").sample(n=6000, random_state=42))
used |= set(train.index) | set(calibration.index)
VAEDetector(features).fit(
    train, calibration, epochs=15
).save("models/vae_v4_known.pth")

# evaluate_hybrid.py skips these rows so that it only scores unseen traffic.
joblib.dump(sorted(used), "processed/vae_v4_used_rows.pkl")
print("Saved models/vae_v4_normal.pth and models/vae_v4_known.pth")
