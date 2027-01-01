"""Train and test the EVT + VAE detectors on the original packet captures.

normal detector: trained on normal captures only. "Is this an attack at all?"
known detector:  trained on normal and known attack captures. "Is this a kind of
                 traffic nobody showed me?"
MITM and Fingerprinting are never used for training or for the thresholds.

Usage: python train_capture_vae.py [folder with "Attack traffic" and "Normal traffic"]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from capture_features import FEATURES, extract
from vae_detector import VAEDetector, save_bundle

DEFAULT_FOLDER = "datasets/Edge-IIOTset/Edge-IIoTset dataset"
UNKNOWN = ("MITM", "OS Fingerprinting")
SEED = int(os.environ.get("SEED", 42))


def load(path):
    unknown = path.name.startswith(UNKNOWN)
    # Unknown captures are small and only tested, so keep all their packets
    table = extract(path, per_protocol=None if unknown else 3000)
    table["capture"] = path.stem
    table["kind"] = ("unknown" if unknown else
                     "normal" if "Normal traffic" in path.parts else "known")
    # Neighbouring packets share their history. Splitting whole blocks of time
    # keeps near-copies of training rows out of the test rows.
    block = np.arange(len(table)) * 100 // len(table)
    order = np.random.default_rng(1).permutation(100)[block]
    table["split"] = np.select([order < 60, order < 80], ["train", "calibration"], "test")
    return table


def load_all():
    """Read every capture under the folder given on the command line."""
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FOLDER)
    paths = sorted(folder.rglob("*.pcap"))
    if not paths:
        raise SystemExit(f"No .pcap files under {folder}")
    print(f"Reading {len(paths)} captures...")
    with ProcessPoolExecutor(max_workers=4) as pool:
        data = pd.concat(pool.map(load, paths), ignore_index=True)
    return data


def fit(table, **options):
    weight = options.pop("weight_features")
    return VAEDetector(FEATURES, weight).fit(
        table[table["split"] == "train"], table[table["split"] == "calibration"],
        epochs=40, seed=SEED, **options)


def is_unknown(table, normal_vae, known_vae):
    return normal_vae.is_anomaly(table) & known_vae.is_anomaly(table)


def main():
    data = load_all()

    print("Training normal detector...")
    normal_vae = fit(data[data["kind"] == "normal"], weight_features=True, target_fpr=0.005)
    print("Training known-traffic detector...")
    known_vae = fit(data[data["kind"] != "unknown"], weight_features=False, target_fpr=0.04)
    os.makedirs("models", exist_ok=True)
    save_bundle("models/capture_vae.pth", normal_vae, known_vae, [], "")

    test = data[(data["kind"] == "unknown") | (data["split"] == "test")].copy()
    test["alarm"] = normal_vae.is_anomaly(test)
    test["labelled_unknown"] = is_unknown(test, normal_vae, known_vae)
    columns = ["alarm", "labelled_unknown"]
    print("\n===== UNSEEN PACKETS, % =====")
    print((test.groupby(["kind", "capture"])[columns].mean() * 100).round(2)
          .assign(packets=test.groupby(["kind", "capture"]).size()).to_string())
    normal = test[test["kind"] == "normal"]
    print(f"\nAll normal test packets: {normal['alarm'].mean():.2%} alarms")

    # Does the model react to the spoofing, or only to other things that are
    # special about the MITM capture? Change just the ARP history and compare.
    print("\n===== WHAT MAKES MITM LOOK UNKNOWN =====")
    mitm = test[test["capture"].str.startswith("MITM")]
    attacker = mitm[mitm["sender"] == mitm["sender"].value_counts().idxmax()]
    quiet = attacker.assign(
        arp_addresses=attacker["arp_addresses"].clip(upper=1),
        sent_arp_reply=0, sent_arp_request=0)
    same_device = normal[normal["sender"] == attacker["sender"].iloc[0]]
    spoofing = same_device.assign(
        arp_addresses=2, sent_arp_reply=12, sent_packets=same_device["sent_packets"] + 12)
    for name, rows in (
        ("attacker in the MITM capture", attacker),
        ("  the same without its ARP history", quiet),
        ("same device in normal captures", same_device),
        ("  the same with spoofing added", spoofing),
    ):
        print(f"{name:38s} {is_unknown(rows, normal_vae, known_vae).mean():7.2%} "
              "labelled unknown")


if __name__ == "__main__":
    main()
