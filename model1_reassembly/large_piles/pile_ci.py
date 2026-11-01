"""95% intervals for the pile metrics, by resampling whole pages (joins on one page are not
independent, so a per-join binomial interval would be too narrow).

    python model1_reassembly/large_piles/pile_ci.py <pile> <solution.json> [<solution.json> ...] [--boot 2000]

A join counts towards the page of its left strip; a wrong join between two pages counts towards
the left strip's page."""
import json
import sys
from pathlib import Path

import numpy as np

from strip.contract import GroundTruth
from strip.global_solve import review_budget, review_order


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    nboot = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 2000
    if "--boot" in sys.argv:
        args.remove(str(nboot))
    pile, sols = Path(args[0]), [Path(a) for a in args[1:]]
    gt = GroundTruth.load(pile / "ground_truth.json")
    page_of, truth, tpage = {}, [], []
    pages = list(gt.pages)
    for k, (pid, page) in enumerate(gt.pages.items()):
        s = [x for x in page.strip_ids if x is not None]
        page_of.update({x: k for x in s})
        truth += list(zip(s, s[1:]))
        tpage += [k] * (len(s) - 1)
    good = set(truth) | {(b, a) for a, b in truth}
    joins = [tuple(j) for f in sols for j in json.loads(f.read_text())["joins"]]
    found = {(a, b) for a, b, _ in joins} | {(b, a) for a, b, _ in joins}
    ok = np.array([(a, b) in good for a, b, _ in joins])
    conf = np.array([c for *_, c in joins])
    jpage = np.array([page_of[a] for a, *_ in joins])
    rec = np.array([(a, b) in found for a, b in truth])
    tpage = np.array(tpage)
    P = len(pages)
    jby = [np.flatnonzero(jpage == k) for k in range(P)]
    tby = [np.flatnonzero(tpage == k) for k in range(P)]

    def metrics(pick):
        j = np.concatenate([jby[k] for k in pick])
        t = np.concatenate([tby[k] for k in pick])
        o = review_order(conf[j], conf[j], "margin")
        return rec[t].mean(), ok[j].mean(), review_budget(o, ok[j], 0.999)

    est = metrics(range(P))
    rng = np.random.default_rng(0)
    B = np.array([metrics(rng.integers(0, P, P)) for _ in range(nboot)])
    lo, hi = np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0)
    out = {name: [round(float(e), 4), round(float(l), 4), round(float(h), 4)]
           for name, e, l, h in zip(["joins_found", "precision", "review_999"], est, lo, hi)}
    print(json.dumps({"pile": pile.name, "pages": P, "joins": len(joins), **out}))


if __name__ == "__main__":
    main()
