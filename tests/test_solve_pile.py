"""solve_pile.py helpers: run from any folder, part datasets, blank-strip lengths."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

pymupdf = pytest.importorskip("pymupdf")

SOLVE_PILE = Path(__file__).resolve().parents[1] / "model1_reassembly/large_piles/solve_pile.py"


def load():
    spec = importlib.util.spec_from_file_location("solve_pile", SOLVE_PILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pile(tmp_path_factory):
    from strip.shredder import Params, shred
    d = tmp_path_factory.mktemp("pile")
    doc = pymupdf.open()
    pg = doc.new_page(width=200, height=140)
    for r in range(8):
        pg.insert_text((12, 20 + 14 * r), f"Strana red {r} ministarstvo", fontsize=10)
    doc.save(d / "tiny.pdf")
    shred([d / "tiny.pdf"], d / "ds", Params(dpi=200, strip_mm=6, seed=1))
    return d / "ds"


def test_sh_uses_this_interpreter_from_repo_root(monkeypatch, tmp_path):
    sp = load()
    seen = {}
    monkeypatch.setattr(sp.subprocess, "run", lambda args, **kw: seen.update(args=args, **kw))
    monkeypatch.chdir(tmp_path)
    sp.sh(sp.LARGE / "run_pile.py", tmp_path / "x")
    assert seen["args"][0] == sys.executable and seen["cwd"] == sp.ROOT
    assert all(Path(a).is_absolute() for a in seen["args"][1:])
    assert all(Path(c[k]).is_absolute() for c in sp.PIPE.values() for k in ("edgenet", "cal", "rerank"))


def test_subset_new_folder_and_dangling_links(pile, tmp_path):
    sp = load()
    man = json.loads((pile / "manifest.json").read_text())
    ids = {e["id"] for e in man["pieces"][:3]}
    out = tmp_path / "deep" / "part"                 # parent does not exist yet
    sp.subset(pile, ids, out)
    links = [out / e["file"] for e in man["pieces"][:3]]
    assert all(p.resolve() == (pile / e["file"]).resolve() for p, e in zip(links, man["pieces"][:3]))
    # a link left from a pile that has since moved: replaced, not an error
    links[0].unlink()
    os.symlink(tmp_path / "gone.jpg", links[0])
    sp.subset(pile, ids, out)
    assert links[0].exists() and links[0].resolve() == (pile / man["pieces"][0]["file"]).resolve()


def test_lengths_ignore_scan_margins(pile, tmp_path):
    sp = load()
    man = json.loads((pile / "manifest.json").read_text())
    e = man["pieces"][0]
    img = cv2.imread(str(pile / e["file"]))
    bg = [int(v) for v in img[0, 0]]
    big = tmp_path / "ds"
    (big / "pieces").mkdir(parents=True)
    pad = cv2.copyMakeBorder(img, 0, 0, 400, 400, cv2.BORDER_CONSTANT, value=bg)   # wide scan margin
    cv2.imwrite(str(big / e["file"]), pad)
    (big / "manifest.json").write_text(json.dumps({**man, "pieces": [e]}))
    raw = max(img.shape[:2])
    a = sp.lengths(pile, [e["id"]])[e["id"]]
    b = sp.lengths(big, [e["id"]])[e["id"]]
    assert abs(a - b) <= 4 and b < raw + 400


def synthetic_pile(n_normal, n_sideways, seed=0):
    """Feed log-odds and lengths as on the dev piles: confident calls of the right sign, 9% of
    each feed with a weak call of either sign (ruled lines), some blank strips (NaN)."""
    rng = np.random.default_rng(seed)
    side = np.r_[np.zeros(n_normal, bool), np.ones(n_sideways, bool)]
    lo = np.where(side, rng.uniform(3, 15, len(side)), rng.uniform(-25, -3, len(side)))
    weak = rng.random(len(side)) < 0.09
    lo[weak] = rng.uniform(0.2, 1.4, weak.sum()) * np.where(side[weak] | (rng.random(weak.sum()) < 0.8), 1, -1)
    lo[rng.random(len(side)) < 0.1] = np.nan
    ids = [f"s{k:04d}" for k in range(len(side))]
    length = dict(zip(ids, np.where(side, 2480, 3508).tolist()))
    return ids, lo, side, length


def test_route_weak_calls_do_not_split_a_normal_pile():
    sp = load()
    ids, lo, side, length = synthetic_pile(400, 0)
    assert sp.pile_decision(lo)["feed"] == "mixed"          # the old rule: every inked call counts
    def no_lengths(some):
        raise AssertionError("lengths are only needed for a mixed pile")
    dec, to_side, _ = sp.route(ids, lo, no_lengths)
    assert dec["feed"] == "normal" and to_side == set()
    dec, to_side, _ = sp.route(*synthetic_pile(0, 400)[:2], no_lengths)
    assert dec["feed"] == "sideways" and len(to_side) == 400


def test_route_mixed_pile_uncertain_strips_by_length():
    sp = load()
    ids, lo, side, length = synthetic_pile(300, 300)
    dec, to_side, L = sp.route(ids, lo, lambda some: {i: length[i] for i in some})
    assert dec["feed"] == "mixed"
    unsure = {i for i, v in zip(ids, lo) if not (np.isfinite(v) and abs(v) > sp.CONFIDENT)}
    assert set(L) == unsure and unsure
    assert to_side == {i for i, s in zip(ids, side) if s}
