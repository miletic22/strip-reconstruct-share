"""The published evaluation protocol for strip-shredded documents.

Paixão et al. (TIFS 2018, CVPR 2020) report, for single-page reconstruction,
the mean ± sd over pages of the neighbour-comparison accuracy: each page's
strips are solved on their own, and accuracy is the share of the n - 1
adjacencies in the solver's order that are true neighbours. (For the
multi-page setting use evaluate.literature_accuracy on a whole dataset.)

Every compatibility model and solver in this project reports these numbers so
they can be put next to the papers'.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .contract import GroundTruth


def page_instances(gt: GroundTruth) -> dict[str, list[str]]:
    """Present piece ids per page, in true order."""
    return {pid: [s for s in page.strip_ids if s is not None] for pid, page in gt.pages.items()
            if sum(s is not None for s in page.strip_ids) >= 2}


def order_accuracy(order: list[str], truth: list[str]) -> float:
    """Share of the n - 1 adjacencies in `order` that are true neighbours (skipping
    missing strips, as in true_pairs)."""
    nxt = {a: b for a, b in zip(truth, truth[1:])}
    if len(order) < 2:
        return 1.0
    return sum(nxt.get(a) == b for a, b in zip(order, order[1:])) / (len(order) - 1)


def single_page(gt: GroundTruth, solve_page: Callable[[list[str]], list[str]],
                shuffle_seed: int = 0) -> dict:
    """Solve each page on its own and report the papers' mean ± sd accuracy.

    `solve_page` gets the page's piece ids in a random order and must return
    them all, ordered top to bottom (= left to right on a vertically shredded
    page after the 90° rotation the converters apply).
    """
    rng = np.random.default_rng(shuffle_seed)
    accs, perfect = {}, 0
    for page_id, truth in page_instances(gt).items():
        ids = list(truth)
        rng.shuffle(ids)
        order = solve_page(ids)
        if sorted(order) != sorted(truth):
            raise ValueError(f"{page_id}: solver must return each piece exactly once")
        accs[page_id] = order_accuracy(order, truth)
        perfect += order == truth
    a = np.array(list(accs.values()))
    return {"mean": float(a.mean()), "sd": float(a.std()), "n_pages": len(a),
            "perfect_pages": perfect / len(a), "per_page": accs}
