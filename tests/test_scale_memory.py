"""strip.scale without holding every strip: bands made in the workers, turned views from
reversed bands, the shortlist kept per block of rows. Same numbers as the old way."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from strip.contract import load_manifest
from strip.deep.bands import piece_bands, stack_bands
from strip.deep.compat import EMB_POOL, view_bands
from strip.deep.model import STRIDE
from strip.features import make_views
from strip.pieces import load_dataset
from strip.scale import flip_views, shortlist

pymupdf = pytest.importorskip("pymupdf")


@pytest.fixture(scope="module")
def pile(tmp_path_factory):
    from strip.shredder import Params, shred
    d = tmp_path_factory.mktemp("scale")
    doc = pymupdf.open()
    pg = doc.new_page(width=170, height=160)
    for r in range(9):
        pg.insert_text((12, 20 + 14 * r), f"Ministarstvo pravde red {r}", fontsize=10)
    doc.save(d / "p.pdf")
    shred([d / "p.pdf"], d / "ds", Params(dpi=300, strip_mm=6, seed=4, flip_prob=0.5))
    return d / "ds"


def test_bands_in_workers_and_turned_views_match_make_views(pile):
    man = load_manifest(pile)
    pieces = load_dataset(pile, man, workers=2)
    ref = view_bands(make_views(pieces))
    got = flip_views(*stack_bands(load_dataset(pile, man, workers=2, then=piece_bands)))
    for a, b in zip(ref, got):
        assert np.array_equal(a, b)


def shortlist_dense(eb, et, k, max_shift_px=160, block=1024, flips=False):
    """strip.scale.shortlist before the change: the running best over shifts is (m, m)."""
    pool = EMB_POOL // STRIDE
    a = F.avg_pool1d(eb.float().transpose(1, 2), pool, pool).transpose(1, 2).half()
    b = F.avg_pool1d(et.float().transpose(1, 2), pool, pool).transpose(1, 2).half()
    m, q, d = a.shape
    ms = max_shift_px // EMB_POOL
    bp = F.pad(b, (0, 0, ms, ms))
    best = torch.full((m, m), -torch.inf, dtype=torch.float16)
    af = a.reshape(m, q * d)
    for s in range(-ms, ms + 1):
        sh = bp[:, ms + s:ms + s + q].reshape(m, q * d)
        for i in range(0, m, block):
            torch.maximum(best[i:i + block], af[i:i + block] @ sh.T, out=best[i:i + block])
    best = best.float()
    r = torch.arange(m)
    best[r, r] = -torch.inf
    if flips:
        best[r, r ^ 1] = -torch.inf
    return best.topk(k, dim=1).indices.numpy()


@pytest.mark.parametrize("m,block", [(302, 16), (64, 1024)])
def test_blocked_shortlist_matches_dense(m, block):
    g = torch.Generator().manual_seed(m)
    P = 6 * EMB_POOL // STRIDE
    eb = torch.randn(m, P, 8, generator=g).half()
    et = torch.randn(m, P, 8, generator=g).half()
    got = shortlist(eb, et, 7, block=block, flips=True)
    ref = shortlist_dense(eb, et, 7, block=block, flips=True)
    assert np.array_equal(got, ref)
