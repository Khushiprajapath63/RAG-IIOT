"""Detect MITM by ARP spoofing directly from a packet capture.

The Edge-IIoTset CSV stores one packet per row and has no MAC addresses, so it
cannot show ARP spoofing. That needs memory across packets: which device (MAC)
claimed which IP address, and whether anybody had asked for it.

A device is flagged when, within WINDOW seconds, it sends an ARP reply that
nobody requested and it also
  * claims two or more IP addresses, or
  * claims an address that another device claimed.
Every packet it sends is then reported until WINDOW seconds after the last
suspicious reply. Only earlier packets are used, so this also works live.

Usage: python arp_spoof_detector.py capture.pcap [more.pcap ...]
"""
import socket
import sys
from collections import defaultdict

import dpkt

from capture_features import read_capture

WINDOW = 300          # seconds that a claim is remembered
REQUEST_TIMEOUT = 5   # seconds in which a reply counts as an answer

ETH_ARP = 0x0806
ARP_REQUEST, ARP_REPLY = 1, 2


class ArpSpoofDetector:
    def __init__(self):
        self.requests = {}               # (asker IP, wanted IP) -> time
        self.claims = defaultdict(dict)  # MAC -> {IP: last time claimed}
        self.flagged = {}                # MAC -> time of last suspicious reply
        self.alerts = []                 # (time, MAC, claimed IPs), one per device
        self.last_cleanup = float("-inf")

    def update(self, time, frame):
        """Process one Ethernet frame; return True if a flagged device sent it."""
        if len(frame) < 14:
            return False
        if int.from_bytes(frame[12:14], "big") == ETH_ARP and len(frame) >= 42:
            self._arp(time, dpkt.arp.ARP(frame[14:42]))
        last = self.flagged.get(frame[6:12])
        return last is not None and time - last <= WINDOW

    def _forget_old(self, time):
        """Drop what is too old to matter, so long captures do not fill memory."""
        if abs(time - self.last_cleanup) <= WINDOW:  # abs: clocks can be set back
            return
        self.last_cleanup = time
        self.requests = {pair: t for pair, t in self.requests.items()
                         if abs(time - t) <= WINDOW}
        for mac, ips in list(self.claims.items()):
            recent = {ip: t for ip, t in ips.items() if abs(time - t) <= WINDOW}
            if recent:
                self.claims[mac] = recent
            else:
                del self.claims[mac]

    def _arp(self, time, arp):
        self._forget_old(time)
        if arp.op == ARP_REQUEST:
            self.requests[arp.spa, arp.tpa] = time
        if arp.spa == b"\0\0\0\0":  # a probe asks whether an address is free
            return
        self.claims[arp.sha][arp.spa] = time
        if arp.op != ARP_REPLY:
            return

        asked = self.requests.get((arp.tpa, arp.spa))
        if asked is not None and time - asked <= REQUEST_TIMEOUT:
            return
        own = [ip for ip, t in self.claims[arp.sha].items() if time - t <= WINDOW]
        taken = any(
            mac != arp.sha and time - ips.get(arp.spa, float("-inf")) <= WINDOW
            for mac, ips in self.claims.items()
        )
        if len(own) >= 2 or taken:
            if arp.sha not in self.flagged:
                self.alerts.append((time, arp.sha.hex(":"),
                                    sorted(socket.inet_ntoa(ip) for ip in own)))
            self.flagged[arp.sha] = time


def scan(path):
    """Return (packets, packets from flagged devices, seconds to alert, alerts)."""
    detector, packets, hits, start = ArpSpoofDetector(), 0, 0, None
    for time, frame, _ in read_capture(path):
        start = time if start is None else start
        packets += 1
        hits += detector.update(time, frame)
    delay = detector.alerts[0][0] - start if detector.alerts else None
    return packets, hits, delay, detector.alerts


if __name__ == "__main__":
    for path in sys.argv[1:]:
        packets, hits, delay, alerts = scan(path)
        print(f"{path}: {hits}/{packets} packets flagged ({hits / max(packets, 1):.2%})")
        for _, mac, ips in alerts:
            print(f"  ARP spoofing by {mac}, claiming {', '.join(ips)}")
        if alerts:
            print(f"  first alert {delay:.1f} s after the capture started")
