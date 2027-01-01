import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from capture_features import FEATURES, packet_features

MAC = b"\x02\0\0\0\0\x01"


def arp_reply(ip):
    return (b"\x02\0\0\0\0\x02" + MAC + b"\x08\x06" + b"\0\x01\x08\0\x06\x04\0\x02"
            + MAC + socket.inet_aton(ip) + b"\0" * 10)


def tcp(flags, port):
    ip = bytes([0x45]) + b"\0" * 8 + b"\x06" + b"\0" * 10
    return (b"\x02\0\0\0\0\x02" + MAC + b"\x08\0" + ip + (50000).to_bytes(2, "big")
            + port.to_bytes(2, "big") + b"\0" * 9 + bytes([flags]) + b"\0" * 6)


def rows(*events):
    frames = [(time, frame, len(frame)) for time, frame in events]
    return [dict(zip(FEATURES, row())) for _, _, row in packet_features(frames)]


def test_arp_history_counts_replies_and_addresses():
    last = rows((0, arp_reply("10.0.0.2")), (1, arp_reply("10.0.0.3")))[-1]
    assert last["is_arp"] == 1
    assert last["sent_arp_reply"] == 2 and last["arp_addresses"] == 2


def test_history_is_forgotten_after_the_window():
    last = rows((0, arp_reply("10.0.0.2")), (1, tcp(2, 80)), (500, tcp(16, 80)))[-1]
    assert last["sent_packets"] == 1
    assert last["sent_arp_reply"] == 0 and last["arp_addresses"] == 0
    assert last["sent_syn"] == 0


def test_tcp_flags_and_ports():
    first, second = rows((0, tcp(2, 80)), (1, tcp(16, 8000)))
    assert (first["syn"], first["ack"], first["service_target"]) == (1, 0, 1)
    assert (second["syn"], second["ack"], second["service_target"]) == (0, 1, 0)
    assert second["target_ports"] == 2 and second["sent_syn"] == 1
