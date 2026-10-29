import numpy as np

from strip.physical import combine, contour_corr, end_llr, highpass, views


def _contours(n=6, W=600, seed=0):
    """n strips of one page: cut k is shared by strip k's bottom and strip k+1's top."""
    rng = np.random.default_rng(seed)
    cuts = np.cumsum(rng.normal(0, 1, (n + 1, W)), axis=1) * 0.3
    top = cuts[:-1] + rng.normal(0, 0.3, (n, W))
    bot = cuts[1:] + 40 + rng.normal(0, 0.3, (n, W))
    return top.astype(np.float32), bot.astype(np.float32)


def test_contour_finds_shared_cut():
    top, bot = _contours()
    C = contour_corr(highpass(bot, 16), highpass(top, 16), [4])[4]
    np.fill_diagonal(C, -np.inf)
    assert all(C[k].argmax() == k + 1 for k in range(len(C) - 1))


def test_contour_shift_window():
    top, bot = _contours()
    top = np.roll(top, 3, axis=1)                   # j's contour displaced along the strip
    bh, th = highpass(bot, 16), highpass(top, 16)
    C = contour_corr(bh, th, [0, 4])
    assert C[4][0, 1] > C[0][0, 1] + 0.15


def test_views_turn_edges():
    top, bot = _contours(2, 300)
    f = {"ids": np.array(["a", "b"]), "top": top, "bottom": bot, "col_ink": np.zeros_like(top),
         "row_ink": np.zeros((2, 24), np.float32), "rough_top": np.ones(2), "rough_bottom": np.ones(2),
         "thick": np.ones(2), "length": np.array([300, 300]), "ink": np.zeros(2)}
    v = views(f, True)
    # the turned view's top edge is the scan's bottom edge, reversed and negated
    np.testing.assert_allclose(v["top"][1], -bot[0][::-1])
    # a join and its mirror (rot j above rot i) see the same contour correlation
    C = contour_corr(highpass(v["bottom"], 16), highpass(v["top"], 16), [2])[2]
    assert abs(C[0, 2] - C[3, 1]) < 1e-4


def test_end_llr_signs():
    q = 0.05
    assert end_llr(np.array([q]), q)[0] == 0 or abs(end_llr(np.array([q]), q)[0]) < 1e-9
    assert end_llr(np.array([0.99]), q)[0] < -2
    assert 0 < end_llr(np.array([0.001]), q)[0] < 0.06


def test_combine_adds_llr():
    m = 4
    z = {"ids": np.arange(m), "views_flipped": np.zeros(m, bool), "flips": np.array(False),
         "model": np.array("edgenet"), "llr": np.zeros((m, m), np.float32), "S_edge": np.zeros((m, m), np.float32)}
    t = np.ones((m, m))
    out = combine(z, [t], [0.5])
    assert out["llr"][0, 1] == 0.5 and out["llr"][0, 0] == -1e4
    np.testing.assert_allclose(out["L"][0, 1], 0.5 + np.log(1 / 3 / (2 / 3)), rtol=1e-6)
