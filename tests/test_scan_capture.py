import sys
from pathlib import Path

import dpkt
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import capture_hybrid
from capture_hybrid import CaptureHybrid
from scan_capture import scan


def test_empty_capture_has_no_alerts(tmp_path):
    path = tmp_path / "empty.pcap"
    with open(path, "wb") as f:
        dpkt.pcap.Writer(f)
    assert scan(path, model=None) == {}


def test_interrupted_save_keeps_the_old_model(tmp_path, monkeypatch):
    class Part:
        def to_dict(self):
            return {}

    def stop_halfway(_, path):
        Path(path).write_bytes(b"half")
        raise KeyboardInterrupt

    path = tmp_path / "model.pkl"
    path.write_bytes(b"old model")
    monkeypatch.setattr(capture_hybrid.joblib, "dump", stop_halfway)
    with pytest.raises(KeyboardInterrupt):
        CaptureHybrid(None, Part(), Part()).save(path)
    assert path.read_bytes() == b"old model"
