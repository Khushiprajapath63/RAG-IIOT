"""Scan any packet capture and list the alerts per device.

Usage: python scan_capture.py capture.pcap [more.pcap ...]
Needs models/capture_hybrid.pkl from train_capture_hybrid.py.
"""
import sys

from arp_spoof_detector import scan as scan_arp
from capture_features import extract
from capture_hybrid import CaptureHybrid

MIN_SHARE = 0.05  # do not list an alert for under 5% of a device's packets


def scan(path, model):
    """Return {(device, alert): (estimated packets, share of its packets)}."""
    table = extract(path)
    if table.empty:
        return {}
    table["status"] = model.predict(table)["final_status"]
    sent = table.groupby("sender")["weight"].sum()
    found = table[table["status"] != "Normal"].groupby(["sender", "status"])["weight"].sum()
    return {key: (count, count / sent[key[0]]) for key, count in found.items()
            if count / sent[key[0]] >= MIN_SHARE}


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    model = CaptureHybrid.load("models/capture_hybrid.pkl")
    for path in sys.argv[1:]:
        print(f"\n{path}")
        alerts = scan(path, model)
        packets, _, _, spoofing = scan_arp(path)
        if not packets:
            print("  Nothing scanned: the capture has no readable packets")
            continue
        for _, mac, addresses in spoofing:
            print(f"  {mac}  ARP spoofing (MITM), claims {', '.join(addresses)}")
        for (mac, status), (count, part) in sorted(alerts.items(), key=lambda a: -a[1][0]):
            print(f"  {mac}  {status}: about {count:,.0f} packets, {part:.0%} of what it sent")
        if not alerts:
            print("  No alerts from the models")


if __name__ == "__main__":
    main()
