"""strip.deep.calibrate: fit and held-out sets come from disjoint documents."""
import numpy as np

from strip.deep.calibrate import disjoint_sets


def test_fit_and_heldout_share_no_page_or_document():
    docs = [f"d{i % 15}" for i in range(348)]
    fit, held = disjoint_sets(docs, 6, 20, np.random.default_rng(0))
    assert len(fit) == len(held) == 3 and all(len(s) == 20 for s in fit + held)
    fp, hp = set(np.concatenate(fit).tolist()), set(np.concatenate(held).tolist())
    assert not fp & hp
    assert not {docs[i] for i in fp} & {docs[i] for i in hp}
    assert len(hp) == 60                     # enough pages: no page in two held-out sets


def test_small_half_repeats_pages_but_stays_disjoint():
    docs = [f"d{i % 4}" for i in range(20)]
    fit, held = disjoint_sets(docs, 6, 8, np.random.default_rng(1))
    assert not {docs[i] for s in fit for i in s} & {docs[i] for s in held for i in s}
