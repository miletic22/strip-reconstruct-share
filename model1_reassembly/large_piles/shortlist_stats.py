"""How good a pile shortlist (strip.scale, pile_contour.py or pile_rerank.py output) is, per pile.

    uv run python model1_reassembly/large_piles/shortlist_stats.py <out.json> <name> <pile> <sparse.npz> [<name> <pile> <sparse.npz> ...]

Over the views that have a true successor (orientation included; page ends excluded):
  top1     share whose best-scored candidate is the true successor
  recall   share whose true successor is in the shortlist at all
  inked_top1 / blank_top1   among views whose true successor is listed, top1 split by whether
           the view's strip is inked (ink fraction >= 0.002, run_pile.BLANK_INK)
Used to compare EdgeNets on the dev piles (model1_reassembly/docs/robustness_plan.md)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pile_rerank import labels  # noqa: E402

BLANK_INK = 0.002


def stats(pile: Path, sparse: Path) -> dict:
    z = dict(np.load(sparse))
    Y, _ = labels(pile, z)
    g = json.loads((pile / "ground_truth.json").read_text())["pieces"]
    ids = [str(x) for x in z["ids"]]
    inked = np.repeat([g[i]["ink_fraction"] >= BLANK_INK for i in ids], 2)
    has = Y.any(1)
    top = Y[:, 0] & np.isfinite(z["val"][:, 0])
    pages = json.loads((pile / "ground_truth.json").read_text())["pages"].values()
    n_true = 2 * sum(max(0, len([x for x in p["strip_ids"] if x is not None]) - 1) for p in pages)
    return {"views_with_successor": n_true, "views": int(len(Y)),
            "recall": round(float(has.sum() / n_true), 4),
            "top1": round(float(top.sum() / n_true), 4),
            "inked_top1": round(float(top[has & inked].mean()), 4),
            "blank_top1": round(float(top[has & ~inked].mean()), 4) if (has & ~inked).any() else None,
            "listed_inked": int((has & inked).sum())}


def main() -> None:
    out, rest = Path(sys.argv[1]), sys.argv[2:]
    res = json.loads(out.read_text()) if out.exists() else {}
    for name, pile, sparse in zip(rest[::3], rest[1::3], rest[2::3]):
        res[name] = {"pile": pile, "shortlist": sparse, **stats(Path(pile), Path(sparse))}
        print(name, json.dumps(res[name]), flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
