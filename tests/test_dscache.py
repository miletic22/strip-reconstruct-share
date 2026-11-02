"""Feature caches of two piles in folders of the same name (caseA/pile, caseB/pile) stay apart."""
import json

import numpy as np
import pytest

pymupdf = pytest.importorskip("pymupdf")


def make_pile(root, word):
    """A one-page pile shredded with a fixed seed: both piles get the same generic piece ids."""
    from strip.shredder import Params, shred
    root.mkdir(parents=True)
    doc = pymupdf.open()
    pg = doc.new_page(width=200, height=140)
    for r in range(8):
        pg.insert_text((12, 20 + 14 * r), f"{word} red {r} " + word * (1 + r % 3), fontsize=10)
    doc.save(root / "doc.pdf")
    shred([root / "doc.pdf"], root / "pile", Params(dpi=200, strip_mm=6, seed=1))
    return root / "pile"


@pytest.fixture(scope="module")
def piles(tmp_path_factory):
    d = tmp_path_factory.mktemp("cases")
    a, b = make_pile(d / "caseA", "ministarstvo"), make_pile(d / "caseB", "XXXXXXXX")
    assert a.name == b.name
    return a, b


def test_same_ids_different_keys(piles):
    from strip.dscache import cache_file, manifest_ids
    a, b = piles
    assert manifest_ids(a) == manifest_ids(b)          # the case the id asserts cannot catch
    assert cache_file("c", a) != cache_file("c", b)


def test_extract_features_keeps_cases_apart(piles, tmp_path):
    from strip.dscache import cache_file
    from strip.physical import extract_features
    a, b = piles
    fa = extract_features(a, cache_file(tmp_path, a), workers=1)
    fb = extract_features(b, cache_file(tmp_path, b), workers=1)
    assert not np.allclose(fa["ink"], fb["ink"])
    again = extract_features(b, cache_file(tmp_path, b), workers=1)   # from the cache
    np.testing.assert_array_equal(again["ink"], fb["ink"])
    assert len(list(tmp_path.glob("pile_*.npz"))) == 2


def test_cache_with_other_ids_raises(piles, tmp_path):
    from strip.physical import extract_features
    a, _ = piles
    c = tmp_path / "old_name_keyed.npz"
    f = extract_features(a, c, workers=1)
    man = json.loads((a / "manifest.json").read_text())
    man["pieces"] = man["pieces"][1:]
    sub = tmp_path / "pile"
    sub.mkdir()
    (sub / "manifest.json").write_text(json.dumps(man))
    (sub / "pieces").symlink_to(a / "pieces")
    with pytest.raises(ValueError, match="does not belong"):
        extract_features(sub, c)
    assert len(f["ids"]) == len(man["pieces"]) + 1


def test_feed_windows_keep_cases_apart(piles, tmp_path):
    from strip.feed_net import dataset_windows
    a, b = piles
    ia, Xa, _ = dataset_windows(str(a), tmp_path)
    ib, Xb, _ = dataset_windows(str(b), tmp_path)
    assert ia == ib and (Xa.shape != Xb.shape or not np.array_equal(Xa, Xb))
    ib2, Xb2, _ = dataset_windows(str(b), tmp_path)
    np.testing.assert_array_equal(Xb2, Xb)


def test_pile_rerank_features_keep_cases_apart(piles, tmp_path):
    import importlib.util
    from pathlib import Path
    from strip.dscache import manifest_ids
    p = Path(__file__).resolve().parents[1] / "model1_reassembly/large_piles/pile_rerank.py"
    spec = importlib.util.spec_from_file_location("pile_rerank", p)
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    a, b = piles
    ids = manifest_ids(a)
    m = 2 * len(ids)
    idx = np.array([[(r + 2) % m, (r + 4) % m] for r in range(m)], np.int64)
    np.savez(tmp_path / "compat.npz", ids=np.array(ids), idx=idx, val=np.zeros((m, 2), np.float32),
             flips=np.array(True))
    _, Xa, _ = rr.features(a, tmp_path / "compat.npz", tmp_path / "cache")
    _, Xb, _ = rr.features(b, tmp_path / "compat.npz", tmp_path / "cache")
    assert not np.allclose(Xa[..., 1], Xb[..., 1])
