import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from arp_spoof_detector import ArpSpoofDetector

A, B, EVIL = b"\x02" + b"\0" * 4 + b"\x0a", b"\x02" + b"\0" * 4 + b"\x0b", b"\x02" + b"\0" * 4 + b"\xee"


def arp(op, mac, ip, target):
    return (b"\xff" * 6 + mac + b"\x08\x06" + b"\0\x01\x08\0\x06\x04" + bytes([0, op])
            + mac + socket.inet_aton(ip) + b"\0" * 6 + socket.inet_aton(target))


def run(*events):
    detector = ArpSpoofDetector()
    return detector, [detector.update(t, frame) for t, frame in events]


def test_answering_requests_is_normal():
    _, flagged = run(
        (0, arp(1, A, "10.0.0.1", "10.0.0.2")), (1, arp(2, B, "10.0.0.2", "10.0.0.1")),
        (2, arp(1, A, "10.0.0.1", "10.0.0.3")), (3, arp(2, B, "10.0.0.3", "10.0.0.1")))
    assert not any(flagged)


def test_changing_address_without_unrequested_replies_is_normal():
    _, flagged = run((0, arp(1, A, "10.0.0.1", "10.0.0.9")),
                     (9, arp(1, A, "10.0.0.2", "10.0.0.9")))
    assert not any(flagged)


def test_claiming_two_addresses_unasked_is_flagged():
    detector, flagged = run((0, arp(2, EVIL, "10.0.0.2", "10.0.0.1")),
                            (1, arp(2, EVIL, "10.0.0.3", "10.0.0.1")))
    assert flagged == [False, True]
    assert detector.alerts[0][2] == ["10.0.0.2", "10.0.0.3"]


def test_taking_over_another_devices_address_is_flagged():
    _, flagged = run((0, arp(1, B, "10.0.0.2", "10.0.0.1")),
                     (9, arp(2, EVIL, "10.0.0.2", "10.0.0.1")),
                     (10, arp(1, B, "10.0.0.2", "10.0.0.1")))
    assert flagged == [False, True, False]


def test_flag_expires():
    _, flagged = run((0, arp(2, EVIL, "10.0.0.2", "10.0.0.1")),
                     (1, arp(2, EVIL, "10.0.0.3", "10.0.0.1")),
                     (900, b"\xff" * 6 + EVIL + b"\x08\x00"))
    assert flagged == [False, True, False]
