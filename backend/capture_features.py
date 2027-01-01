"""Turn a packet capture into numeric features for the capture-based VAEs.

Each row describes one packet plus what its sender did during the last WINDOW
seconds. The dataset CSV has no such history, and some attacks (such as MITM)
only show in the behaviour of a device, not in any single packet.

No address, port number, checksum or time is stored as a feature, so a model
cannot recognise a capture file by them.
"""
import random
import warnings
from collections import Counter, defaultdict, deque
from itertools import islice

import dpkt
import pandas as pd

WINDOW = 60  # seconds of history per device
MAX_PACKETS = 300_000  # read only the start of very large captures

PROTOCOLS = ["arp", "tcp", "udp", "icmp", "igmp", "ipv6_other", "other"]
IP_PROTOCOLS = {1: "icmp", 2: "igmp", 6: "tcp", 17: "udp", 58: "icmp"}
COUNTED = ["tcp", "udp", "icmp", "syn", "rst", "arp_request", "arp_reply"]
FEATURES = (
    ["length", "to_group", "ipv6", "syn", "ack", "fin", "rst", "push",
     "service_source", "service_target"]
    + [f"is_{p}" for p in PROTOCOLS]
    + ["sent_packets", "sent_bytes", "received_packets",
       "target_devices", "target_ports", "arp_addresses"]
    + [f"sent_{c}" for c in COUNTED]
)


def parse(frame):
    """Return (protocol, is_ipv6, source port, target port, TCP flags, ARP)."""
    kind = int.from_bytes(frame[12:14], "big")
    if kind == 0x0806 and len(frame) >= 42:
        return "arp", 0, 0, 0, 0, (frame[21], frame[28:32])  # operation, sender IP
    if kind == 0x0800 and len(frame) >= 34:
        protocol, start, v6 = frame[23], 14 + (frame[14] & 15) * 4, 0
    elif kind == 0x86DD and len(frame) >= 54:
        protocol, start, v6 = frame[20], 54, 1
        if protocol == 0 and len(frame) >= 62:  # hop-by-hop options
            protocol, start = frame[54], 54 + 8 * (frame[55] + 1)
    else:
        return "other", 0, 0, 0, 0, None
    name = IP_PROTOCOLS.get(protocol, "ipv6_other" if v6 else "other")
    if name in ("tcp", "udp") and len(frame) >= start + 4:
        flags = frame[start + 13] if name == "tcp" and len(frame) > start + 13 else 0
        return (name, v6, int.from_bytes(frame[start:start + 2], "big"),
                int.from_bytes(frame[start + 2:start + 4], "big"), flags, None)
    return name, v6, 0, 0, 0, None


class Device:
    """Running totals of what one device sent in the last WINDOW seconds."""

    def __init__(self):
        self.events, self.totals = deque(), Counter()
        self.targets, self.ports, self.addresses = Counter(), Counter(), Counter()
        self.received = deque()

    def _count(self, event, step):
        _, length, kinds, target, port, address = event
        self.totals["packets"] += step
        self.totals["bytes"] += step * length
        for kind in kinds:
            self.totals[kind] += step
        for counter, key in ((self.targets, target), (self.ports, port),
                             (self.addresses, address)):
            if key:
                counter[key] += step
                if not counter[key]:
                    del counter[key]

    def add(self, event):
        self.events.append(event)
        self._count(event, 1)

    def expire(self, time):
        while self.events and time - self.events[0][0] > WINDOW:
            self._count(self.events.popleft(), -1)
        while self.received and time - self.received[0] > WINDOW:
            self.received.popleft()


def packet_features(frames):
    """Yield (protocol, sender MAC, function that builds the row) per packet."""
    devices = defaultdict(Device)
    for time, frame, length in frames:
        if len(frame) < 14:
            continue
        protocol, v6, source, target, flags, arp = parse(frame)
        to, sender = frame[:6], frame[6:12]
        group = frame[0] & 1

        kinds, address = [protocol], None
        if flags & 2 and not flags & 16:
            kinds.append("syn")
        if flags & 4:
            kinds.append("rst")
        if arp:
            kinds.append("arp_request" if arp[0] == 1 else "arp_reply")
            address = arp[1] if arp[1] != b"\0\0\0\0" else None

        device = devices[sender]
        device.add((time, length, kinds, to, target, address))
        device.expire(time)
        if not group:
            devices[to].received.append(time)
            devices[to].expire(time)

        def row(device=device):
            return [
                length, group, v6, flags >> 1 & 1, flags >> 4 & 1, flags & 1,
                flags >> 2 & 1, flags >> 3 & 1, int(0 < source < 1024),
                int(0 < target < 1024),
                *(int(protocol == p) for p in PROTOCOLS),
                device.totals["packets"], device.totals["bytes"],
                len(device.received), len(device.targets), len(device.ports),
                len(device.addresses), *(device.totals[c] for c in COUNTED),
            ]

        yield protocol, sender.hex(":"), row


def read_capture(path):
    with open(path, "rb") as f:
        try:
            for time, frame in dpkt.pcap.UniversalReader(f):
                yield time, frame, len(frame)
        except dpkt.dpkt.NeedData:
            warnings.warn(f"{path} is cut off; only the packets before that were read")


def extract(path, per_protocol=3000, seed=42):
    """Return sampled rows with their position, sender and protocol.

    Up to `per_protocol` random packets of every protocol are kept, because a
    plain sample of a busy capture would hold almost no ARP or multicast.
    `weight` is how many packets each row stands for.
    """
    rng, seen, kept = random.Random(seed), Counter(), defaultdict(list)
    frames = islice(read_capture(path), MAX_PACKETS)
    for position, (protocol, sender, row) in enumerate(packet_features(frames)):
        seen[protocol] += 1
        slot = len(kept[protocol])
        if per_protocol is not None and slot >= per_protocol:
            slot = rng.randrange(seen[protocol])
            if slot >= per_protocol:
                continue
            kept[protocol][slot] = (position, sender, protocol, *row())
        else:
            kept[protocol].append((position, sender, protocol, *row()))
    table = pd.DataFrame(
        [r for rows in kept.values() for r in rows],
        columns=["position", "sender", "protocol", *FEATURES],
    )
    sizes = table["protocol"].value_counts()
    table["weight"] = table["protocol"].map(lambda p: seen[p] / sizes[p])
    return table.sort_values("position", ignore_index=True)
