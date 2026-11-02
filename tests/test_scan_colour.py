"""Ink and backing colour: coloured ink is kept where the backing cannot show, the measured
backing replaces the calibrated one only when it differs, and unusable backings are refused."""
import warnings
from dataclasses import replace

import cv2
import numpy as np
import pytest

from strip.contract import load_manifest
from strip.deep.bands import BACKING, backing, ink_map
from strip.pieces import CALIBRATED_BACKING, BackingError, check_backing, extract, load_dataset

PAPER = (242, 240, 234)
PEN_BLUE = (25, 45, 140)          # shredder.INKS["pen_blue"]: blue ballpoint, close to the backing


def scan(back, w=900, h=56, pad=24, strokes=None, seed=0):
    """A strip lying on `back`, slightly blurred and noisy; strokes: list of (colour, rows, cols)."""
    img = np.empty((h + 2 * pad, w + 2 * pad, 3), np.float32)
    img[:] = back
    img[pad:pad + h, pad:pad + w] = PAPER
    for colour, rows, cols in strokes or []:
        img[pad + rows[0]:pad + rows[1], pad + cols[0]:pad + cols[1]] = colour
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    img += np.random.default_rng(seed).normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def edge_ink(p):
    """Mean ink in EdgeNet's bands (deep.bands.piece_bands reads ink_map from the edge in)."""
    q = replace(p, ink=ink_map(p))
    return float(np.mean([q.edge_band(s, 24, skip=0).mean() for s in ("top", "bottom")]))


def text_strokes(colour):
    """Letter-sized strokes away from the cut edges, 2 px wide like 10 pt type at 300 dpi."""
    return [(colour, (18, 38), (c, c + 3)) for c in range(60, 840, 9)]


def test_blue_ballpoint_kept_by_ink_any():
    p = extract(scan(CALIBRATED_BACKING, strokes=text_strokes(PEN_BLUE)), "blue")
    assert (p.ink > 0.5).sum() == 0                       # Piece.ink drops it with the backing
    assert (p.ink_any > 0.5).sum() > 2000
    k = extract(scan(CALIBRATED_BACKING, strokes=text_strokes((30, 30, 34))), "black")
    assert abs(int((k.ink_any > 0.5).sum()) - int((k.ink > 0.5).sum())) < 0.02 * (k.ink > 0.5).sum()


def test_blank_strip_on_other_backing_reads_blank():
    for back in [(40, 140, 70), (150, 60, 40)]:          # green, brown card
        p = extract(scan(back), "blank")
        assert np.linalg.norm(p.background - back) < 6
        assert (p.ink_any > 0.5).sum() == 0
        assert edge_ink(p) < 0.005                         # measured backing: the edge blend is no ink
        assert edge_ink(replace(p, background=CALIBRATED_BACKING)) > 0.01   # the old fixed backing


def test_calibrated_backing_snaps():
    p = extract(scan(CALIBRATED_BACKING + 3), "near")
    assert backing(p) is BACKING                            # EdgeNet input exactly as trained


def test_backing_check():
    def pieces(back):
        return [extract(scan(back, seed=s), str(s)) for s in range(3)]
    for back in [(12, 12, 14), (236, 236, 234)]:          # black, white: refused
        with pytest.raises(BackingError):
            check_backing(pieces(back))
    with pytest.warns(UserWarning, match="differs from the calibrated"):
        check_backing(pieces((40, 140, 70)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_backing(pieces(CALIBRATED_BACKING))


def test_blue_text_page_not_blank(tmp_path):
    """A page printed in blue ballpoint colour, shredded by the simulator: under Piece.ink
    every strip looks blank, under ink_any the printed ones do not."""
    pymupdf = pytest.importorskip("pymupdf")
    from strip.shredder import Params, shred
    doc = pymupdf.open()
    pg = doc.new_page(width=170, height=160)
    for r in range(8):
        pg.insert_text((12, 20 + 14 * r), f"Ministarstvo pravde red {r}", fontsize=10,
                       color=tuple(c / 255 for c in PEN_BLUE))
    doc.save(tmp_path / "blue.pdf")
    shred([tmp_path / "blue.pdf"], tmp_path / "ds", Params(dpi=300, strip_mm=6, seed=2))
    ps = load_dataset(tmp_path / "ds", load_manifest(tmp_path / "ds"), workers=2)
    blank = lambda x: (x > 0.5).mean() < 0.002            # run_pile.BLANK_INK
    assert sum(blank(p.ink) for p in ps) >= len(ps) - 1
    assert sum(not blank(p.ink_any) for p in ps) >= len(ps) // 2
