"""Text verification on real shreds: D3 (S-CDIP, development), D1 (S-MARQUES, test),
D2 (S-ISRI-OCR, secondary test), following docs/evaluation_protocol.md.

Per page (single-page protocol, strips upright as the converters give them):
  1. edge log-odds from runs/compat/<name>.npz (learned edge model), sub-matrix of
     the page's pieces; order by global_solve.tsp_paths (LKH, 2 s) = baseline;
  2. text step: local_search on the `weak` joins with the lowest edge margin only
     (margin < tau), one round, no splits; each candidate move is scored by
     edge change + lam * text change, where the text change comes from OCR
     (Tesseract eng; D1 is Portuguese, OCR'd with eng since no por traineddata is
     installed) of a band of strips around the changed seams only, and a local
     multilingual LM (Qwen/Qwen3-0.6B-Base, fp16 on MPS).
  3. neighbour accuracy before/after (benchmark.order_accuracy), seconds per page,
     and a log of every accepted move: whether the text overrode the edge model
     (edge change < 0) and whether the move fixed or broke true joins.

lam and tau are chosen on D3 only (--grid); D1/D2 are run once with the D3 choice
(--lam, --tau). Paired per-page test: Wilcoxon signed-rank on per-page accuracy,
plus a sign test on pages improved vs worsened.

usage:
  uv run --with elkai python scripts/textsearch_benchmarks.py s_cdip --grid
  uv run --with elkai python scripts/textsearch_benchmarks.py s_marques --lam 0.05 --tau 1
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from strip import textsearch as T
from strip.textsearch import paper_gray
from strip.benchmark import order_accuracy, page_instances
from strip.contract import GroundTruth, load_manifest
from strip.global_solve import tsp_paths

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/textsearch"


def load_gray(name: str, workers: int = 8, ds: Path | None = None):
    cache = OUT / f"cache_{name}_gray.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    from strip.pieces import load_dataset
    ds = ds or ROOT / "data" / name
    pieces = load_dataset(ds, load_manifest(ds), workers)
    out = ([p.id for p in pieces], [paper_gray(p) for p in pieces])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(out))
    return out


def baseline(name: str, ids: list[str], L: np.ndarray, gt: GroundTruth, time_limit: float):
    cache = OUT / f"bench_{name}_tsp.json"
    if cache.exists():
        return json.loads(cache.read_text())
    pos = {p: k for k, p in enumerate(ids)}
    res = {}
    for pid, truth in page_instances(gt).items():
        nodes = np.array([pos[p] for p in truth])
        rng = np.random.default_rng(0)
        nodes = nodes[rng.permutation(len(nodes))]          # the solver never sees true order
        sub = L[np.ix_(nodes, nodes)].astype(np.float64)
        np.fill_diagonal(sub, -1e4)
        chains = tsp_paths(sub, False, None, "lkh", time_limit, 0)
        order = [int(nodes[v]) for c in chains for v in c]
        res[pid] = {"order": order, "truth": [pos[p] for p in truth]}
    cache.write_text(json.dumps(res))
    return res


def acc(order, truth) -> float:
    return order_accuracy([str(x) for x in order], [str(x) for x in truth])


def wilcoxon(a, b) -> dict:
    from scipy.stats import binomtest, wilcoxon as wx
    a, b = np.asarray(a), np.asarray(b)
    d = b - a
    up, down = int((d > 0).sum()), int((d < 0).sum())
    out = {"pages": len(d), "improved": up, "worsened": down, "mean_before": float(a.mean()),
           "mean_after": float(b.mean()), "sd_before": float(a.std()), "sd_after": float(b.std())}
    if up + down:
        out["sign_test_p"] = float(binomtest(up, up + down, 0.5).pvalue)
        out["wilcoxon_p"] = float(wx(a, b, zero_method="wilcox").pvalue) if (d != 0).sum() >= 1 else 1.0
    return out


def run_page(ts, L, order, truth, lam, tau, weak, budget):
    """local_search on one page; returns new order and per-move log."""
    nodes = sorted(set(order))
    idx = {v: k for k, v in enumerate(nodes)}
    sub = L[np.ix_(nodes, nodes)].astype(np.float64)
    np.fill_diagonal(sub, -1e4)
    # local_search works on node ids of the full piece list; give it a full-size view
    # of the sub-matrix through a small wrapper array indexed by global ids
    Lg = np.full((max(nodes) + 1, max(nodes) + 1), -1e4, np.float64)
    Lg[np.ix_(nodes, nodes)] = sub
    t0 = time.time()
    chains, log = T.local_search(ts, [list(order)], Lg, budget=budget, lam=lam, n_weak=weak, max_margin=tau,
                                 max_rounds=1, allow_split=False, text_focus=False, prefilter=6,
                                 paired_only=True)
    new = chains[0]
    moves = []
    for m in log.accepted:
        moves.append({k: (list(v) if isinstance(v, tuple) else v) for k, v in m.items()})
    return new, moves, time.time() - t0, log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--lm", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--lang", default="eng", help="Tesseract language, or 'auto' (Serbian: srp or "
                    "srp_latn from the page's ground-truth text script)")
    ap.add_argument("--data", type=Path, default=None, help="dataset dir (default data/<name>)")
    ap.add_argument("--compat", type=Path, default=None, help="default runs/compat/<name>.npz")
    ap.add_argument("--latin", action="store_true", help="LM transliterates to Latin (Serbian LMs)")
    ap.add_argument("--edge-shift", action="store_true",
                    help="align neighbouring strips with the edge model's shifts (compat 'shift')")
    ap.add_argument("--grid", action="store_true", help="development grid over lam x tau (D3 only)")
    ap.add_argument("--lam", type=float, nargs="+", default=[0.05])
    ap.add_argument("--tau", type=float, nargs="+", default=[1.0])
    ap.add_argument("--weak", type=int, default=6, help="max weak joins per page")
    ap.add_argument("--budget", type=int, default=60)
    ap.add_argument("--pages", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--align", type=int, default=25)
    ap.add_argument("--band-px", type=int, default=300)
    ap.add_argument("--time-limit", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.grid and not (args.name == "s_cdip" or args.name.startswith("sr_dev")):
        raise SystemExit("tuning is allowed on D3 (s_cdip) and Serbian train shreds (sr_dev*) only")
    if args.grid:
        args.lam, args.tau = [0.0, 0.03, 0.05, 0.1], [1.5]   # D3 run used [0.03, 0.05, 0.1] x [1.5, 3.0]

    data = args.data or ROOT / "data" / args.name
    gt = GroundTruth.load(data / "ground_truth.json")
    ids, gray = load_gray(args.name, args.workers, data)
    z = np.load(args.compat or ROOT / "runs/compat" / f"{args.name}.npz", allow_pickle=False)
    cid = [str(x) for x in z["ids"]]
    perm = np.array([cid.index(p) for p in ids])
    L = z["L"][np.ix_(perm, perm)]
    shift_fn = T.edge_shift_fn(z["shift"][np.ix_(perm, perm)], gray) if args.edge_shift else None
    t0 = time.time()
    base = baseline(args.name, ids, L, gt, args.time_limit)
    print(f"baseline {len(base)} pages in {time.time() - t0:.0f}s", flush=True)

    from strip.lm import LineScorer
    lm = LineScorer(args.lm, batch=32, latin=args.latin)
    keys = sorted(base)
    if args.pages:
        keys = keys[:args.pages]
    rows = []
    for k, pid in enumerate(keys):
        order, truth = base[pid]["order"], base[pid]["truth"]
        lang = args.lang
        if lang == "auto":
            from strip.serbian import is_cyrillic
            lang = "srp" if is_cyrillic(gt.pages[pid].text or "") else "srp_latn"
        ts = T.TextScorer(gray, lm, flips=False, lang=lang, band_px=args.band_px, align=args.align,
                          shift_fn=shift_fn,
                          workers=args.workers)
        a0 = acc(order, truth)
        true_set = set(zip(truth, truth[1:]))
        for tau in args.tau:
            for lam in args.lam:
                new, moves, sec, log = run_page(ts, L, order, truth, lam, tau, args.weak, args.budget)
                a1 = acc(new, truth)
                # every accepted move: did the text override the edge model, and was it right?
                for m in moves:
                    m["override"] = m["edge"] < 0
                    tb = sum(p in true_set for c in m.pop("before") for p in zip(c, c[1:]))
                    ta = sum(p in true_set for c in m.pop("after") for p in zip(c, c[1:]))
                    m["net_fixed"] = ta - tb
                rows.append({"page": pid, "lam": lam, "tau": tau, "n": len(truth), "before": a0, "after": a1,
                             "sec": sec, "ocr_calls": ts.ocr_calls, "evaluated": log.evaluated,
                             "moves": moves, "order": new})
                print(f"[{k + 1}/{len(keys)}] {pid} tau={tau} lam={lam}: {a0:.3f} -> {a1:.3f} "
                      f"moves={len(moves)} eval={log.evaluated} {sec:.1f}s", flush=True)
    summary = {}
    for tau in args.tau:
        for lam in args.lam:
            sel = [r for r in rows if r["lam"] == lam and r["tau"] == tau]
            s = wilcoxon([r["before"] for r in sel], [r["after"] for r in sel])
            ov = [m for r in sel for m in r["moves"] if m["override"]]
            s["overrides"] = len(ov)
            s["overrides_right"] = sum(m.get("net_fixed", 0) > 0 for m in ov)
            s["overrides_wrong"] = sum(m.get("net_fixed", 0) < 0 for m in ov)
            s["sec_per_page"] = float(np.mean([r["sec"] for r in sel]))
            summary[f"tau={tau} lam={lam}"] = s
            print(f"tau={tau} lam={lam}: {json.dumps(s)}", flush=True)
    out = Path(args.out or OUT / f"bench_{args.name}{'_grid' if args.grid else ''}.json")
    out.write_text(json.dumps({"summary": summary, "protocol": vars(args), "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    main()
