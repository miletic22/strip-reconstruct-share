"""Scan resolution at load time: a 600 dpi pile is brought to the models' 300 dpi, and a
scan with no known resolution is refused."""
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from strip.contract import load_manifest
from strip.pieces import ASSUME_DPI_ENV, MODEL_DPI, ScanResolutionError, load_dataset

pymupdf = pytest.importorskip("pymupdf")

BLANK_PX = 200          # strip.feed / strip.feed_net: fewer dark pixels than this is a blank strip


def _pile(d, dpi):
    """One small page shredded at `dpi`; its bottom rows are left blank, so some strips are."""
    from strip.shredder import Params, shred
    pdf = d / "tiny.pdf"
    if not pdf.exists():
        doc = pymupdf.open()
        pg = doc.new_page(width=170, height=220)
        for r in range(6):
            pg.insert_text((12, 20 + 14 * r), f"Ministarstvo pravde red {r}", fontsize=10)
        doc.save(pdf)
    ds = d / f"ds{dpi}"
    gt = shred([pdf], ds, Params(dpi=dpi, strip_mm=6, seed=3))
    return ds, gt


def _by_position(ds, gt, **kw):
    pieces = {p.id: p for p in load_dataset(ds, load_manifest(ds), workers=2, **kw)}
    return [pieces[pid] for pid in sorted(pieces, key=lambda p: gt.pieces[p].strip_index)]


@pytest.fixture(scope="module")
def piles(tmp_path_factory):
    d = tmp_path_factory.mktemp("dpi")
    return _pile(d, 300), _pile(d, 600)


def test_600_dpi_pile_loads_at_model_dpi(piles):
    (ds3, gt3), (ds6, gt6) = piles
    a, b = _by_position(ds3, gt3), _by_position(ds6, gt6)
    assert len(a) == len(b) > 4
    # the two simulations draw their own cut jitter and torn-off ends, so strips agree in
    # size, not to the pixel
    for p, q in zip(a, b):
        assert ((p.ink > 0.5).sum() < BLANK_PX) == ((q.ink > 0.5).sum() < BLANK_PX)
    assert abs(np.median([q.width / p.width for p, q in zip(a, b)]) - 1) < 0.02   # page height
    assert abs(np.median([q.height for q in b]) - np.median([p.height for p in a])) < 4
    ink = lambda ps: np.mean([(p.ink > 0.5).mean() for p in ps])
    assert abs(ink(b) - ink(a)) < 0.005
    assert any((p.ink > 0.5).sum() < BLANK_PX for p in a)     # the page really has blank strips


def test_600_dpi_read_as_stored_is_twice_as_long(piles):
    """What the pipeline saw before the resolution was read: every length doubled."""
    (ds3, gt3), (ds6, gt6) = piles
    man = load_manifest(ds6)
    man["scenario"]["dpi"] = MODEL_DPI                        # a manifest that lies
    (ds6 / "manifest.json").write_text(json.dumps(man))
    try:
        a, b = _by_position(ds3, gt3), _by_position(ds6, gt6)
        assert np.median([q.width / p.width for p, q in zip(a, b)]) > 1.9
    finally:
        man["scenario"]["dpi"] = 600
        (ds6 / "manifest.json").write_text(json.dumps(man))


def test_missing_dpi_is_refused(piles, tmp_path, monkeypatch):
    (ds3, gt3), _ = piles
    ds = tmp_path / "nodpi"
    shutil.copytree(ds3, ds)
    man = load_manifest(ds)
    del man["scenario"]["dpi"]
    (ds / "manifest.json").write_text(json.dumps(man))
    monkeypatch.delenv(ASSUME_DPI_ENV, raising=False)
    with pytest.raises(ScanResolutionError, match="resolution unknown"):
        load_dataset(ds, man, workers=1)
    ref = _by_position(ds3, gt3)
    got = _by_position(ds, gt3, assume_dpi=300)
    assert all(np.array_equal(p.ink, q.ink) for p, q in zip(ref, got))
    monkeypatch.setenv(ASSUME_DPI_ENV, "300")
    assert len(load_dataset(ds, man, workers=1)) == len(ref)


def test_file_dpi_used_and_checked(piles, tmp_path, monkeypatch):
    """A scan's own density (here PNG pHYs) stands in for a missing manifest value, and a
    manifest value it contradicts is refused."""
    _, (ds6, gt6) = piles
    ds = tmp_path / "png"
    (ds / "pieces").mkdir(parents=True)
    man = load_manifest(ds6)
    for e in man["pieces"]:
        f = f"pieces/{e['id']}.png"
        Image.open(ds6 / e["file"]).save(ds / f, dpi=(600, 600))
        e["file"] = f
    del man["scenario"]["dpi"]
    (ds / "manifest.json").write_text(json.dumps(man))
    monkeypatch.delenv(ASSUME_DPI_ENV, raising=False)
    got = _by_position(ds, gt6)
    ref = _by_position(ds6, gt6)
    assert all(np.allclose(p.ink, q.ink, atol=1e-6) for p, q in zip(ref, got))
    man["scenario"]["dpi"] = 300
    with pytest.raises(ScanResolutionError, match="image file says 600x600"):
        load_dataset(ds, man, workers=1)
