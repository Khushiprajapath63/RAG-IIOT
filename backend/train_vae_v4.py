"""Train the two VAE + EVT detectors used by the hybrid detector.

normal detector: trained on Normal only. "Is this an attack at all?"
known detector:  trained on Normal + known attacks. "Is it a kind of traffic
                 the SVM was never taught?"
MITM and Fingerprinting are never used for training or calibration.
"""
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from vae_detector import VAEDetector, file_sha256, save_bundle

UNKNOWN = ["MITM", "Fingerprinting"]
# Per-packet noise and counters, which say nothing about normal behaviour.
NOISE = ["tcp.checksum", "icmp.checksum", "tcp.ack_raw", "icmp.transmit_timestamp"]

DATASET = "processed/cleaned_dataset.csv"

dataset_sha256 = file_sha256(DATASET)
df = pd.read_csv(DATASET, low_memory=False)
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
normal_vae = VAEDetector([f for f in features if f not in NOISE], weight_features=True).fit(
    train, calibration, epochs=40, target_fpr=0.005
)

# target_fpr here is the share of known traffic that will be called unknown.
# Raising it labels more unknown attacks, at the cost of more wrong labels.
print("Training known-traffic detector...")
known = df[~df["Attack_type"].isin(UNKNOWN)]
# The timestamp and checksum columns stay here: whether they are filled at all
# separates ICMP timestamp probes from an ICMP flood.
train, calibration = split(
    known.groupby("Attack_type").sample(n=6000, random_state=42))
used |= set(train.index) | set(calibration.index)
known_vae = VAEDetector(features).fit(
    train, calibration, epochs=40, target_fpr=0.04
)

# evaluate_hybrid.py skips the used rows so that it only scores unseen traffic.
save_bundle("models/vae_v4.pth", normal_vae, known_vae, sorted(used), dataset_sha256)
print("Saved models/vae_v4.pth")
