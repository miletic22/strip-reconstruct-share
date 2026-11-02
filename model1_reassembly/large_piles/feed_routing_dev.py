"""Feed routing on the dev piles: strip calls, the pile decision, and what each routing rule costs.

    uv run python model1_reassembly/large_piles/feed_routing_dev.py measure <pile> <out.npz> <cache_dir> [normal|sideways]
    uv run python model1_reassembly/large_piles/feed_routing_dev.py report <out.json> <pile.npz>...

measure (heavy: loads every strip): each strip's feed_net log-odds and window logits, its length
as extracted, its true feed (<pile>/feed_truth.json, else the last argument) and its true
page and position. report (light): routing before (every inked strip's call counts toward the
pile decision) and after (solve_pile.route), and, as a bound only, what voting over each
uncertain strip's true neighbours would give."""
import json
import sys
from pathlib import Path

import numpy as np


def measure(pile: Path, out: Path, cache: Path, feed: str | None = None) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from solve_pile import lengths
    from strip.feed_net import dataset_windows, window_logits
    ids, X, owner = dataset_windows(str(pile), cache)
    lg = window_logits(X)
    s, c = np.bincount(owner, lg, len(ids)), np.bincount(owner, minlength=len(ids))
    lo = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    L = lengths(pile, ids)
    ft = pile / "feed_truth.json"
    truth = json.loads(ft.read_text()) if ft.exists() else {i: feed for i in ids}
    g = json.loads((pile / "ground_truth.json").read_text())
    page, pos = {}, {}
    for k, p in enumerate(g["pages"].values()):
        for j, x in enumerate(p["strip_ids"]):
            if x is not None:
                page[x], pos[x] = k, j
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=np.array(ids), lo=lo, lg=lg, owner=owner, length=np.array([L[i] for i in ids]),
             sideways=np.array([truth[i] == "sideways" for i in ids]),
             page=np.array([page.get(i, -1) for i in ids]), pos=np.array([pos.get(i, -1) for i in ids]))
    print(f"{pile.name}: {len(ids)} strips, {np.isfinite(lo).sum()} inked, "
          f"{int((lo[np.isfinite(lo)] > 0).sum())} called sideways -> {out}")


def before(lo, L, length_px):
    """The routing solve_pile.py shipped with: the pile decided from every inked strip's call."""
    from strip.feed_net import pile_decision
    dec = pile_decision(lo)
    if dec["feed"] != "mixed":
        return dec, np.full(len(lo), dec["feed"] == "sideways")
    return dec, np.where(np.isfinite(lo), lo > 0, L < length_px)


def neighbour_bound(lo, side, pg, pos, sure, k=3):
    """Uncertain and blank strips re-routed by the mean clipped log-odds of the confident strips
    within k places on their true page: a bound on fragment voting, not a usable rule."""
    at = {(a, b): i for i, (a, b) in enumerate(zip(pg, pos))}
    out = side.copy()
    for i in np.flatnonzero(~sure):
        v = [np.clip(lo[j], -5, 5) for d in range(-k, k + 1) if d
             for j in [at.get((pg[i], pos[i] + d))] if j is not None and sure[j]]
        if v:
            out[i] = np.mean(v) > 0
    return out


def report(out: Path, npzs: list[Path]) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import solve_pile as sp
    res = {"confident": sp.CONFIDENT, "length_px": sp.LENGTH_PX, "piles": {}}
    for f in npzs:
        z = np.load(f)
        ids, lo, L, y = [str(i) for i in z["ids"]], z["lo"], z["length"], z["sideways"]
        inked = np.isfinite(lo)
        row = {"strips": len(ids), "inked": int(inked.sum()), "true_sideways": int(y.sum())}
        d0, s0 = before(lo, L, sp.LENGTH_PX)
        length = dict(zip(ids, L.tolist()))
        d1, side, _ = sp.route(ids, lo, lambda some: {i: length[i] for i in some})
        s1 = np.array([i in side for i in ids])
        sure = inked & (np.abs(lo) > sp.CONFIDENT)
        for name, d, s in (("before", d0, s0), ("after", d1, s1),
                           ("after_true_neighbour_bound", d1, neighbour_bound(lo, s1, z["page"], z["pos"], sure)
                            if d1["feed"] == "mixed" else s1)):
            row[name] = {"feed": d["feed"], "sideways_share": d["sideways_share"],
                         "misrouted": int((s != y).sum()), "misrouted_inked": int(((s != y) & inked).sum())}
        row["weak_calls"] = int((inked & ~sure).sum())
        res["piles"][f.stem] = row
        print(f.stem, json.dumps(row), flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), Path(sys.argv[4]).resolve(),
                *sys.argv[5:6])
    else:
        report(Path(sys.argv[2]), [Path(a) for a in sys.argv[3:]])
