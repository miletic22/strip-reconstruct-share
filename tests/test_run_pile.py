"""run_pile.py (step 6 of solve_pile.py) on a tiny simulated pile, with and without ground truth."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("elkai")

RUN_PILE = Path(__file__).resolve().parents[1] / "model1_reassembly/large_piles/run_pile.py"


def load_run_pile():
    spec = importlib.util.spec_from_file_location("run_pile", RUN_PILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pile(tmp_path_factory):
    """Two small pages shredded by the simulator, and a shortlist built from the truth:
    each view's true successor at +4, a few random views at -4."""
    from strip.shredder import Params, shred
    d = tmp_path_factory.mktemp("pile")
    doc = pymupdf.open()
    for k in range(2):
        pg = doc.new_page(width=200, height=140)
        for r in range(8):
            pg.insert_text((12, 20 + 14 * r), f"Strana {k} red {r} ministarstvo", fontsize=10)
    doc.save(d / "tiny.pdf")
    ds = d / "ds"
    gt = shred([d / "tiny.pdf"], ds, Params(dpi=200, strip_mm=6, seed=1))
    ids = list(gt.pieces)
    pos = {p: k for k, p in enumerate(ids)}
    up = lambda p: 2 * pos[p] + int(gt.pieces[p].flipped)
    succ = {}
    for page in gt.pages.values():
        s = [x for x in page.strip_ids if x is not None]
        for a, b in zip(s, s[1:]):
            succ[up(a)], succ[up(b) ^ 1] = up(b), up(a) ^ 1
    rng = np.random.default_rng(0)
    m, K = 2 * len(ids), 6
    idx = np.full((m, K), -1, np.int64)
    val = np.full((m, K), -np.inf, np.float32)
    for r in range(m):
        others = [c for c in rng.permutation(m) if c // 2 != r // 2 and c != succ.get(r)][:K - 1]
        cand = ([succ[r]] if r in succ else []) + others
        idx[r, :len(cand)] = cand
        val[r, :len(cand)] = [4.0 if c == succ.get(r) else -4.0 + 0.1 * rng.random() for c in cand]
    np.savez(d / "rerank.npz", ids=np.array(ids), idx=idx, val=val)
    return ds, d / "rerank.npz", gt


def run(monkeypatch, ds, npz, out, *extra):
    monkeypatch.setattr(sys, "argv", ["run_pile.py", str(ds), str(npz), str(out), "555", "0.4", "15", "-1", *extra])
    load_run_pile().main()
    return json.loads(out.read_text())


def test_run_pile_without_ground_truth(pile, tmp_path, monkeypatch):
    ds, npz, gt = pile
    scored = run(monkeypatch, ds, npz, tmp_path / "scored.json")
    assert "scored" not in scored and scored["join_precision"] == 1.0
    assert (tmp_path / "scored_detail.json").exists()

    # the same pile with its ground truth taken away, as a real pile comes
    real = tmp_path / "real"
    real.mkdir()
    (real / "manifest.json").write_text((ds / "manifest.json").read_text())
    (real / "pieces").symlink_to(ds / "pieces")
    res = run(monkeypatch, real, npz, tmp_path / "real.json")
    assert res["scored"] is False
    assert not {"neighbour", "join_precision", "shortlist_recall", "review_999"} & set(res)
    assert not (tmp_path / "real_detail.json").exists()
    sol = json.loads((tmp_path / "real_solution.json").read_text())
    assert res["n_joins"] == len(sol["joins"]) == scored["n_joins"]
    # the solve does not see the truth: same joins either way
    assert sol["joins"] == json.loads((tmp_path / "scored_solution.json").read_text())["joins"]


def test_run_pile_join_calibration(pile, tmp_path, monkeypatch):
    """The 8th argument maps each join's margin confidence through the calibration file,
    with ground truth and without it, and keeps the joins themselves."""
    from strip import join_cal
    ds, npz, gt = pile
    cal = Path(__file__).resolve().parents[1] / "models/scale/pile_join_cal_normal.json"
    run(monkeypatch, ds, npz, tmp_path / "raw.json")
    raw = json.loads((tmp_path / "raw_solution.json").read_text())["joins"]
    want = join_cal.apply(join_cal.load(cal), np.array([c for *_, c in raw]))
    real = tmp_path / "real"
    real.mkdir()
    (real / "manifest.json").write_text((ds / "manifest.json").read_text())
    (real / "pieces").symlink_to(ds / "pieces")
    for d, name in ((ds, "cal"), (real, "realcal")):
        res = run(monkeypatch, d, npz, tmp_path / f"{name}.json", str(cal))
        joins = json.loads((tmp_path / f"{name}_solution.json").read_text())["joins"]
        assert [j[:2] for j in joins] == [j[:2] for j in raw]
        assert np.allclose([c for *_, c in joins], want)
    assert res["scored"] is False


def test_solution_records_provenance(pile, tmp_path, monkeypatch):
    """solution.json says how it was made: confidence kind, Settings, each model file's SHA256
    (as the earlier stages recorded it in the shortlist's info), the arguments and the commit."""
    from strip.contract import Solution
    from strip.weights import read_sums, record
    ds, npz, gt = pile
    root = Path(__file__).resolve().parents[1]
    rerank = Path("models/scale/pile_rerank_normal.joblib")
    z = dict(np.load(npz))
    info = {"rerank": str(rerank), "models": {"rerank": record(root / rerank)}}
    np.savez(tmp_path / "info.npz", **z, info=np.array(json.dumps(info)))
    sums = read_sums()

    res = run(monkeypatch, ds, tmp_path / "info.npz", tmp_path / "raw.json")
    assert res["timing"]["rerank"] == str(rerank) and "models" not in res["timing"]
    prov = Solution.load(tmp_path / "raw_solution.json").provenance
    assert prov["confidence"] == "margin"
    assert prov["settings"]["method"] == "tsp" and prov["settings"]["confidence"] == "margin"
    assert prov["models"]["rerank"]["sha256"] == sums[(root / rerank).resolve()]
    assert prov["args"] == sys.argv[1:]
    assert prov["git"]["commit"] is None or len(prov["git"]["commit"]) == 40

    cal = root / "models/scale/pile_join_cal_normal.json"
    run(monkeypatch, ds, tmp_path / "info.npz", tmp_path / "cal.json", str(cal))
    prov = Solution.load(tmp_path / "cal_solution.json").provenance
    assert prov["confidence"] == "margin_platt"
    assert prov["models"]["join_calibration"] == {"path": str(cal), "sha256": sums[cal.resolve()]}
    assert set(prov["models"]) == {"rerank", "join_calibration"}


def test_solution_without_provenance_keeps_the_old_format(tmp_path):
    from strip.contract import Solution
    Solution(chains=[["a", "b"]], joins=[("a", "b", 0.9)]).save(tmp_path / "s.json")
    assert set(json.loads((tmp_path / "s.json").read_text())) == {"chains", "flipped", "joins"}
    Solution(chains=[["a"]], provenance={"confidence": "margin"}).save(tmp_path / "p.json")
    assert Solution.load(tmp_path / "p.json").provenance == {"confidence": "margin"}
