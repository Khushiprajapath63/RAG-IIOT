import socket
import sys
from pathlib import Path

import dpkt
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from alert_profiles import ARP_SPOOFING, PROFILES
from capture_features import extract
from explain_incident import behaviour, collect, main, report, spoofing_victims
from threat_intel import ThreatIntel

INTEL = ThreatIntel()
EVIL, VICTIM = b"\x02" + b"\0" * 4 + b"\xee", b"\x02" + b"\0" * 4 + b"\x0a"
UNKNOWN = "Potential Unknown Attack"


def device(**extra):
    return {"device": "02:00", "packets": 10, "share": 0.5, "opened": 0,
            "spoofed_by": {}, "spoofer": False, "behaviour": [], **extra}


class SameAnswer:
    def __init__(self, status):
        self.status = status

    def predict(self, table):
        return pd.DataFrame({"final_status": np.full(len(table), self.status)},
                            index=table.index)


def write_spoofing(path):
    def reply(ip):
        return (VICTIM + EVIL + b"\x08\x06" + b"\0\x01\x08\0\x06\x04\0\x02" + EVIL
                + socket.inet_aton(ip) + VICTIM + socket.inet_aton("10.0.0.1"))

    with open(path, "wb") as f:
        writer = dpkt.pcap.Writer(f)
        for second in range(4):
            writer.writepkt(reply("10.0.0.2"), ts=second)
            writer.writepkt(reply("10.0.0.3"), ts=second + 0.5)
        writer.writepkt(EVIL + VICTIM + b"\x08\x00" + b"\0" * 46, ts=9)


def test_every_known_alert_gets_a_report():
    for name, profile in PROFILES.items():
        text = report("x.pcap", {name: [device()]}, INTEL)
        assert profile["title"] in text and profile["techniques"][0] in text
        assert ("not an exact match" in text) == (profile["fit"] == "partial")


def test_attacker_and_victim_are_told_apart(tmp_path):
    path = tmp_path / "spoof.pcap"
    write_spoofing(path)
    alerts = collect(path, SameAnswer(UNKNOWN))
    assert list(alerts) == [ARP_SPOOFING, UNKNOWN]
    assert [d["device"] for d in alerts[ARP_SPOOFING]] == [EVIL.hex(":")]
    attacker, victim = alerts[UNKNOWN]
    assert attacker["spoofer"] and attacker["spoofed_by"] == {}
    assert not victim["spoofer"] and victim["spoofed_by"] == {EVIL.hex(":"): 8}
    text = report("spoof.pcap", alerts, INTEL)
    assert "T0830" in text and "probably a victim" in text


def test_capture_without_alerts(tmp_path):
    path = tmp_path / "quiet.pcap"
    with open(path, "wb") as f:
        dpkt.pcap.Writer(f).writepkt(EVIL + VICTIM + b"\x08\x00" + b"\0" * 46, ts=1)
    assert collect(path, SameAnswer("Normal")) == {}
    assert "No alerts" in report("quiet.pcap", {}, INTEL)


def test_unknown_alert_gives_leads_only_when_something_stands_out():
    row = {"arp_addresses": 1, "target_ports": 3, "target_devices": 2, "sent_packets": 40}
    assert behaviour(pd.DataFrame([row])) == []
    text = report("x.pcap", {UNKNOWN: [device()]}, INTEL)
    assert "no technique is suggested" in text and "/techniques/" not in text

    found = behaviour(pd.DataFrame([row, {**row, "target_ports": 900}]))
    text = report("x.pcap", {UNKNOWN: [device(behaviour=found)]}, INTEL)
    assert "900 different ports" in text and "T0846.001" in text
    assert "leads, not a match" in text


def test_requested_replies_do_not_make_a_victim(tmp_path):
    def arp(op, to, mac, ip, target):
        return (to + mac + b"\x08\x06" + b"\0\x01\x08\0\x06\x04" + bytes([0, op]) + mac
                + socket.inet_aton(ip) + b"\0" * 6 + socket.inet_aton(target))

    path = tmp_path / "asked.pcap"
    with open(path, "wb") as f:
        writer = dpkt.pcap.Writer(f)
        for second in range(0, 50, 10):
            writer.writepkt(arp(1, b"\xff" * 6, VICTIM, "10.0.0.1", "10.0.0.2"), ts=second)
            writer.writepkt(arp(2, VICTIM, EVIL, "10.0.0.2", "10.0.0.1"), ts=second + 1)
    assert spoofing_victims(path, {EVIL.hex(":"): ["10.0.0.2"]}) == {}


def test_arp_alert_from_a_device_missing_in_the_sample(tmp_path, monkeypatch):
    path = tmp_path / "spoof.pcap"
    write_spoofing(path)
    monkeypatch.setattr("explain_incident.extract", lambda p: extract(p).query("sender == ''"))
    monkeypatch.setattr("explain_incident.scan", lambda p, m: {})
    assert collect(path, None)[ARP_SPOOFING][0]["opened"] == 0


def test_report_never_overwrites_a_capture(tmp_path, monkeypatch):
    path = tmp_path / "x.pcap"
    path.write_bytes(b"capture")
    monkeypatch.setattr(sys, "argv", ["explain_incident.py", str(path), "--out", str(path)])
    with pytest.raises(SystemExit):
        main()
    assert path.read_bytes() == b"capture"
