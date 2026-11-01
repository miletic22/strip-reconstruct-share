"""Text-level verification on contract datasets (data/shred_sr_*) and solver outputs.

Pieces are extracted with strip.pieces (deskew, crop, ink map); the text scorer
reads 255 - 255 * ink, with flips (view 2k = piece k as scanned, 2k + 1 = turned
180 degrees) and lengthwise alignment of neighbouring strips (align px).

  prefer   per ground-truth page: true order vs injected errors (as textsearch_dev)
  repair   per ground-truth page (the papers' single-page protocol): start from
           the solver's order of that page's pieces (--solution: the page's pieces
           in the order they appear in the solution's chains) or from injected
           errors (--targets), edge log-odds from --compat (ids, L over pieces or
           views), and run local_search. Reports neighbour accuracy before/after.

usage:
  uv run python scripts/textsearch_real.py prefer data/shred_sr_x --pages 20
  uv run python scripts/textsearch_real.py repair data/shred_sr_x --compat runs/compat/shred_sr_x.npz \
      --solution runs/.../solution.json --lam 0.1
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from textsearch_dev import chains_acc, corrupt, load_lm, start_order, summarize_prefer, synthetic_L  # noqa: E402

from strip import textsearch as T
from strip.textsearch import paper_gray  # noqa: E402
from strip.contract import GroundTruth, Solution, load_manifest  # noqa: E402
from strip.pieces import load_dataset  # noqa: E402
from strip.serbian import is_cyrillic  # noqa: E402


def load(dataset: Path, workers: int = 8):
    man = load_manifest(dataset)
    gt = GroundTruth.load(dataset / "ground_truth.json")
    pieces = load_dataset(dataset, man, workers)
    ids = [p.id for p in pieces]
    gray = [paper_gray(p) for p in pieces]
    return ids, gray, gt


def page_truth(gt: GroundTruth, ids: list[str]) -> dict[str, list[int]]:
    pos = {p: k for k, p in enumerate(ids)}
    out = {}
    for pid, page in gt.pages.items():
        nodes = [2 * pos[s] + int(gt.pieces[s].flipped) for s in page.strip_ids if s is not None and s in pos]
        if len(nodes) >= 6:
            out[pid] = nodes
    return out


def lang_of(gt: GroundTruth, pid: str) -> str | None:
    text = gt.pages[pid].text or ""
    if sum(c.isalpha() for c in text) < 50:
        return None
    return "srp" if is_cyrillic(text) else "srp_latn"


def views_L(L: np.ndarray, n: int) -> np.ndarray:
    """Piece-level L (n x n, as scanned) to views (2n x 2n) with the mirror rule."""
    if L.shape[0] == 2 * n:
        return L
    V = np.full((2 * n, 2 * n), -50.0, np.float32)
    V[0::2, 0::2] = L
    V[1::2, 1::2] = L.T          # b^1 -> a^1 is the same contact as a -> b
    return V


def prefer(args) -> None:
    ids, gray, gt = load(Path(args.dataset), args.workers)
    pages = page_truth(gt, ids)
    lm = load_lm(args.lm)
    rng = random.Random(args.seed)
    keys = sorted(pages)
    rng.shuffle(keys)
    rows = []
    for k, pid in enumerate(keys[:args.pages]):
        truth = pages[pid]
        foreign = [v for q in keys if q != pid for v in pages[q]][:200]
        ts = T.TextScorer(gray, lm, flips=True, lang=lang_of(gt, pid), align=args.align, workers=args.workers)
        jobs = [(kind, bad) for kind in args.kinds for _ in range(args.reps)
                if (bad := corrupt(truth, kind, rng, foreign)) is not None]
        T.prefetch(ts, [([truth], [b]) for _, b in jobs])
        script = "cyrillic" if ts.lang == "srp" else "latin" if ts.lang else "unknown"
        for kind, bad in jobs:
            d = T.text_delta(ts, [truth], [bad])
            rows.append({"page": pid, "script": script, "mm": "dataset", "kind": kind, "delta": d,
                         "prefers_true": d < 0, "tie": d == 0})
        print(f"[{k + 1}] {pid} n={len(truth)} ocr={ts.ocr_calls} {ts.ocr_seconds:.0f}s", flush=True)
    s = summarize_prefer(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": s, "protocol": vars(args), "rows": rows}, indent=1, default=str))
    print(json.dumps(s, indent=1))


def repair(args) -> None:
    ids, gray, gt = load(Path(args.dataset), args.workers)
    n = len(ids)
    pages = page_truth(gt, ids)
    lm = load_lm(args.lm)
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    Lfull = None
    if args.compat:
        z = np.load(args.compat, allow_pickle=False)
        cid = [str(x) for x in z["ids"]]
        order = [cid.index(p) for p in ids]
        L = z["L"]
        if L.shape[0] == 2 * len(cid):
            vo = np.array([2 * o + f for o in order for f in (0, 1)])
            Lfull = L[np.ix_(vo, vo)]
        else:
            Lfull = views_L(L[np.ix_(order, order)], n)
    sol_seq = None
    if args.solution:
        sol = Solution.load(Path(args.solution))
        flipped = set(sol.flipped)
        pos = {p: k for k, p in enumerate(ids)}
        sol_seq = [2 * pos[p] + (p in flipped) for c in sol.chains for p in c]
    keys = sorted(pages)
    rng.shuffle(keys)
    rows = []
    for k, pid in enumerate(keys[:args.pages]):
        truth = pages[pid]
        members = {v // 2 for v in truth}
        starts = []
        if sol_seq is not None:
            starts.append(("solver", [v for v in sol_seq if v // 2 in members]))
        for t in args.targets:
            starts.append((f"inject{t}", start_order(truth, t, rng, flips=True)))
        ts = T.TextScorer(gray, lm, flips=True, lang=lang_of(gt, pid), align=args.align, workers=args.workers)
        for name, start in starts:
            if Lfull is not None:
                L = Lfull
            else:
                L = synthetic_L(2 * n, truth, start, nrng)
            tp = [v // 2 for v in truth]
            a0 = chains_acc([[v // 2 for v in start]], tp)
            for lam in args.lam:
                t0 = time.time()
                chains, log = T.local_search(ts, [start], L, budget=args.budget, lam=lam,
                                             break_logodds=args.break_logodds, allow_split=False)
                a1 = chains_acc([[v // 2 for v in c] for c in chains], tp)
                rows.append({"page": pid, "start": name, "lam": lam, "n": len(truth), "start_acc": a0,
                             "end_acc": a1, "moves": len(log.accepted), "sec": time.time() - t0})
                print(f"[{k + 1}] {pid} {name} lam={lam}: {a0:.3f} -> {a1:.3f} "
                      f"moves={len(log.accepted)} {time.time() - t0:.0f}s", flush=True)
    summary = {}
    for name in sorted({r["start"] for r in rows}):
        for lam in args.lam:
            sel = [r for r in rows if r["start"] == name and r["lam"] == lam]
            if sel:
                summary[f"{name} lam={lam}"] = {"n": len(sel),
                                                "start": round(float(np.mean([r["start_acc"] for r in sel])), 4),
                                                "end": round(float(np.mean([r["end_acc"] for r in sel])), 4),
                                                "sec": round(float(np.mean([r["sec"] for r in sel])), 1)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "protocol": vars(args), "rows": rows}, indent=1,
                                         default=str))
    print(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prefer", "repair"])
    ap.add_argument("dataset")
    ap.add_argument("--pages", type=int, default=20)
    ap.add_argument("--lm", default="jerteh/gpt2-vrabac")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--align", type=int, default=40)
    ap.add_argument("--kinds", nargs="+", default=["swap", "segment", "foreign", "flip"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--compat")
    ap.add_argument("--solution")
    ap.add_argument("--targets", type=float, nargs="*", default=[])
    ap.add_argument("--lam", type=float, nargs="+", default=[0.1])
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--break-logodds", type=float, default=-2.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or f"runs/textsearch/{args.cmd}_{Path(args.dataset).name}.json"
    {"prefer": prefer, "repair": repair}[args.cmd](args)


if __name__ == "__main__":
    main()
