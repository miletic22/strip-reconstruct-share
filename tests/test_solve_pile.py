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
    assert all(Path(c[k]).is_absolute() for c in sp.PIPE.values() for k in ("edgenet", "cal", "rerank", "join_cal"))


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


def fake_steps(sp, monkeypatch, fail=False):
    """sh() that writes its output (the argument under .partial_*) and a sibling, as run_pile does."""
    calls = []

    def sh(*args):
        calls.append(args)
        out = next(Path(a) for a in args if ".partial_" in str(a))
        if fail:
            out.write_bytes(b"half")
            raise KeyboardInterrupt
        out.write_text(f"run {len(calls)}")
        out.with_name(out.stem + "_solution.json").write_text("{}")
    monkeypatch.setattr(sp, "sh", sh)
    return calls


def test_stage_reruns_only_when_inputs_change(tmp_path, monkeypatch):
    sp = load()
    calls = fake_steps(sp, monkeypatch)
    model = tmp_path / "m.pt"
    model.write_bytes(b"weights v1")
    out = tmp_path / "part.json"
    k1 = sp.stage(out, "prev", ["step.py", out, "--x", "1"], [model])
    assert len(calls) == 1 and out.read_text() == "run 1" and (tmp_path / "part_solution.json").exists()
    assert sp.stage(out, "prev", ["step.py", out, "--x", "1"], [model]) == k1 and len(calls) == 1
    sp.stage(out, "prev", ["step.py", out, "--x", "2"], [model])        # arguments
    sp.stage(out, "prev2", ["step.py", out, "--x", "2"], [model])       # an earlier step
    model.write_bytes(b"weights v2")
    sp._SHA.clear()
    sp.stage(out, "prev2", ["step.py", out, "--x", "2"], [model])       # the model's bytes
    assert len(calls) == 4 and out.read_text() == "run 4"
    assert not list(tmp_path.glob(".partial_*"))


def test_killed_stage_is_redone(tmp_path, monkeypatch):
    sp = load()
    out = tmp_path / "x_sparse.npz"
    fake_steps(sp, monkeypatch)
    sp.stage(out, "a", ["step.py", out], [])
    fake_steps(sp, monkeypatch, fail=True)
    with pytest.raises(KeyboardInterrupt):
        sp.stage(out, "b", ["step.py", out], [])                     # inputs changed, killed
    assert out.read_text() == "run 1"                                 # the old file, whole
    assert not out.with_name(out.name + ".stamp").exists()            # but no longer marked done
    calls = fake_steps(sp, monkeypatch)
    sp.stage(out, "a", ["step.py", out], [])                          # even the old inputs rerun
    assert len(calls) == 1


def test_subset_drops_strips_and_truth_from_an_earlier_run(pile, tmp_path):
    sp = load()
    man = json.loads((pile / "manifest.json").read_text())
    ids = [e["id"] for e in man["pieces"]]
    out = tmp_path / "part"
    sp.subset(pile, set(ids[:4]), out)
    assert (out / "ground_truth.json").exists()
    real = tmp_path / "real"                                          # the same pile without truth
    real.mkdir()
    (real / "manifest.json").write_text((pile / "manifest.json").read_text())
    (real / "pieces").symlink_to(pile / "pieces")
    sp.subset(real, set(ids[2:4]), out)
    assert sorted(p.name for p in (out / "pieces").iterdir()) == sorted(Path(e["file"]).name for e in man["pieces"][2:4])
    assert not (out / "ground_truth.json").exists()


def test_savez_atomic_leaves_no_partial(tmp_path):
    from strip.dscache import savez_atomic
    savez_atomic(tmp_path / "a.npz", x=np.arange(3))
    assert [p.name for p in tmp_path.iterdir()] == ["a.npz"]
    np.testing.assert_array_equal(np.load(tmp_path / "a.npz")["x"], np.arange(3))


def test_run_part_wiring(pile, tmp_path, monkeypatch):
    sp = load()
    calls = fake_steps(sp, monkeypatch)
    ids = [e["id"] for e in json.loads((pile / "manifest.json").read_text())["pieces"]]
    ds = tmp_path / "run_normal"
    sp.subset(pile, set(ids[:4]), ds)
    sp.run_part("normal", ds, tmp_path)
    assert len(calls) == 4 and all("--cache-dir" in map(str, c) for c in calls[1:3])
    sp.run_part("normal", ds, tmp_path)
    assert len(calls) == 4                                            # nothing changed
    sp.subset(pile, set(ids[:3]), ds)                                 # one strip routed elsewhere
    sp.run_part("normal", ds, tmp_path)
    assert len(calls) == 8


def test_join_calibration_change_reruns_run_pile(pile, tmp_path, monkeypatch):
    sp = load()
    cal = tmp_path / "pile_join_cal_normal.json"
    cal.write_text('{"a": 1.0}')
    monkeypatch.setitem(sp.PIPE, "normal", {**sp.PIPE["normal"], "join_cal": cal})
    calls = fake_steps(sp, monkeypatch)
    ids = [e["id"] for e in json.loads((pile / "manifest.json").read_text())["pieces"]]
    ds = tmp_path / "run_normal"
    sp.subset(pile, set(ids[:4]), ds)
    sp.run_part("normal", ds, tmp_path)
    assert len(calls) == 4 and str(cal) in map(str, calls[3])
    cal.write_text('{"a": 2.0}')                                      # refitted calibration, same path
    sp._SHA.clear()
    sp.run_part("normal", ds, tmp_path)
    assert len(calls) == 5 and "run_pile.py" in str(calls[4][0])      # only the last step
