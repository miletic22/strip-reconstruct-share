import shutil
import sys
from pathlib import Path

import pytest
import torch

from strip.weights import OPT_OUT, ROOT, SUMS, WeightsError, read_sums, sha256, torch_load, verified

SHIPPED = ROOT / "models/deep/rhythm_s0.pt"


def _listed_copy(tmp_path):
    """A copy of a shipped checkpoint at tmp/models/, listed in tmp/models/SHA256SUMS."""
    (tmp_path / "models").mkdir()
    p = tmp_path / "models" / SHIPPED.name
    shutil.copy(SHIPPED, p)
    sums = tmp_path / "models" / "SHA256SUMS"
    sums.write_text(f"{sha256(p)}  models/{p.name}\n")
    return p, sums


def test_listed_file_loads(tmp_path):
    p, sums = _listed_copy(tmp_path)
    assert verified(p, sums) == p


def test_tampered_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(OPT_OUT, "1")              # the opt-out covers unlisted files, never changed ones
    p, sums = _listed_copy(tmp_path)
    data = bytearray(p.read_bytes())
    data[len(data) // 2] ^= 0xFF
    p.write_bytes(bytes(data))
    with pytest.raises(WeightsError, match="does not match"):
        verified(p, sums)


def test_unlisted_file_is_refused_unless_opted_out(tmp_path, monkeypatch):
    monkeypatch.delenv(OPT_OUT, raising=False)
    p = tmp_path / "mine.pt"
    torch.save({"state": {"w": torch.zeros(2)}}, p)
    with pytest.raises(WeightsError, match="not listed"):
        torch_load(p)
    monkeypatch.setenv(OPT_OUT, "1")
    assert torch_load(p)["state"]["w"].shape == (2,)


def test_shipped_weights_match_sums():
    listed = read_sums()
    files = {p.resolve() for p in (ROOT / "models").rglob("*") if p.is_file() and p != SUMS and p.name != ".DS_Store"}
    assert files == set(listed), "run: uv run python tools/weights_sums.py --write"
    sys.path.insert(0, str(ROOT / "tools"))
    from weights_sums import main
    assert main() == 0
    for p in sorted(listed):
        if p.suffix == ".pt":
            torch_load(p)                          # weights_only=True loads every shipped checkpoint
