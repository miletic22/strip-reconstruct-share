"""Development harness for text-level verification (strip.textsearch), independent
of the shredder, the edge model and the solver.

Pages: real Serbian government PDFs (data/sr_gov_pdfs/train; never test while
tuning), rendered at 300 dpi grayscale, cut into vertical strips of 4, 5 or 6 mm
at a random offset, each strip mildly degraded (Gaussian blur sigma 0.4-0.8,
noise sigma 3, JPEG quality 75-90) and rotated 90 degrees clockwise. Strips
without ink are dropped (as in the published protocol).

  prefer   does the text score prefer the true order over a corrupted one?
           error types: adjacent swap, misplaced segment (2-4 strips moved),
           foreign strip (from another page) inserted, one strip turned 180.
           Measured with the band score (what search uses) and, for a subset,
           whole-page OCR.
  repair   start from orders with ~80/90/95% neighbour accuracy (mixed injected
           errors) and run local_search. Edge log-odds are synthetic but
           consistent with the errors: true joins ~ N(2, 1.5), impostors
           ~ N(-4, 1.5), and every wrong join in the start order gets a true-like
           value + 1 (the edge model preferred the error, which is why the
           solver made it). --lam-grid tunes lambda; --edge-free uses text only.
  examples write seam images and their OCR text to runs/textsearch/.

usage:
  uv run python model1_reassembly/single_page/textsearch_dev.py prefer --pages 40 --out runs/textsearch/prefer.json
  uv run python model1_reassembly/single_page/textsearch_dev.py repair --pages 12 --lam-grid 0,0.5,1,2,4 --out ...
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from strip import textsearch as T

ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- pages

def page_list(split: str = "train", min_chars: int = 800, seed: int = 0) -> list[dict]:
    rows = [r for r in csv.DictReader(open(ROOT / "data/sr_gov_pdfs/sources.csv"))
            if r["split"] == split and (ROOT / f"data/sr_gov_pdfs/{split}/{r['file']}").exists()
            and int(r["chars"]) >= min_chars]
    seen, out = set(), []
    for r in rows:
        if r["file"] not in seen:
            seen.add(r["file"])
            out.append(r)
    random.Random(seed).shuffle(out)
    return out


def pick(pages: list[dict], n: int, offset: int = 0) -> list[dict]:
    """n pages, half Cyrillic, half Latin, skipping the first `offset` of each."""
    cyr = [p for p in pages if p["script"] == "cyrillic"][offset:offset + (n + 1) // 2]
    lat = [p for p in pages if p["script"] == "latin"][offset:offset + n // 2]
    return cyr + lat


def render(pdf: Path, dpi: int = 300) -> np.ndarray:
    with pymupdf.open(pdf) as d:
        pix = d[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


def degrade(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), rng.uniform(0.4, 0.8))
    x = np.clip(x + rng.normal(0, 3.0, x.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 91))])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)


def slice_page(gray: np.ndarray, mm: float, rng: np.random.Generator, dpi: int = 300) -> list[np.ndarray]:
    """Vertical strips, left to right, each rotated 90 degrees clockwise; blank ones dropped."""
    w = mm / 25.4 * dpi
    off = rng.uniform(0, w)
    edges = [0] + [int(round(off + k * w)) for k in range(int((gray.shape[1] - off) / w) + 1)
                   if 0 < off + k * w < gray.shape[1]] + [gray.shape[1]]
    out = []
    for x0, x1 in zip(edges, edges[1:]):
        if x1 - x0 < 0.5 * w:
            continue
        s = gray[:, x0:x1]
        if (s < 128).sum() < 30:
            continue
        out.append(np.ascontiguousarray(np.rot90(degrade(s, rng), -1)))
    return out


def neighbour_acc(order: list[int], truth: list[int]) -> float:
    nxt = {a: b for a, b in zip(truth, truth[1:])}
    got = set(zip(order, order[1:]))
    return sum((a, b) in got for a, b in nxt.items()) / max(len(nxt), 1)


def chains_acc(chains: list[list[int]], truth: list[int]) -> float:
    got = {(a, b) for c in chains for a, b in zip(c, c[1:])}
    pairs = list(zip(truth, truth[1:]))
    return sum(p in got for p in pairs) / max(len(pairs), 1)


# ----------------------------------------------------------------------------- corruption
# Orders are over views (flips=True): node 2k = strip k upright, 2k+1 turned 180.

def corrupt(order: list[int], kind: str, rng: random.Random, foreign: list[int]) -> list[int] | None:
    o = list(order)
    n = len(o)
    if kind == "swap":
        p = rng.randrange(1, n - 2)
        o[p], o[p + 1] = o[p + 1], o[p]
    elif kind == "segment":
        m = rng.randint(2, 4)
        s = rng.randrange(0, n - m)
        seg = o[s:s + m]
        rest = o[:s] + o[s + m:]
        choices = [q for q in range(len(rest) + 1) if abs(q - s) >= 3]
        if not choices:
            return None
        q = rng.choice(choices)
        o = rest[:q] + seg + rest[q:]
    elif kind == "foreign":
        p = rng.randrange(2, n - 2)
        o = o[:p] + [rng.choice(foreign)] + o[p:]
    elif kind == "flip":
        p = rng.randrange(1, n - 1)
        o[p] ^= 1
    return o


# ----------------------------------------------------------------------------- LM

def load_lm(name: str):
    from strip.lm import DiscriminatorScorer, LineScorer
    if "bertic" in name or "electra" in name:
        return DiscriminatorScorer(name, batch=32)
    return LineScorer(name, batch=32)


def build_page(row: dict, mm: float, rng: np.random.Generator, foreign_row: dict | None):
    gray = render(ROOT / f"data/sr_gov_pdfs/{row['split']}/{row['file']}")
    strips = slice_page(gray, mm, rng)
    foreign_ids: list[int] = []
    if foreign_row is not None:
        fg = render(ROOT / f"data/sr_gov_pdfs/{foreign_row['split']}/{foreign_row['file']}")
        fs = slice_page(fg, mm, rng)
        pick = rng.choice(len(fs), size=min(6, len(fs)), replace=False)
        foreign_ids = [2 * (len(strips) + k) for k in range(len(pick))]
        strips = strips + [fs[k] for k in pick]
    return strips, foreign_ids


def prefer(args) -> None:
    pages = pick(page_list(args.split), args.pages, args.offset)
    lm = load_lm(args.lm)
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    rows = []
    t_all = time.time()
    for pi, row in enumerate(pages):
        for mm in args.widths:
            foreign_row = pages[(pi + 1) % len(pages)]
            strips, foreign = build_page(row, mm, nrng, foreign_row)
            n_true = len(strips) - len(foreign)
            truth = [2 * k for k in range(n_true)]
            lang = "srp" if row["script"] == "cyrillic" else "srp_latn"
            ts = T.TextScorer(strips, lm, flips=True, lang=lang, band_px=args.band_px, workers=args.workers)
            jobs = []
            for kind in args.kinds:
                for rep in range(args.reps):
                    bad = corrupt(truth, kind, rng, foreign)
                    if bad is not None:
                        jobs.append((kind, rep, bad))
            t0 = time.time()
            T.prefetch(ts, [([truth], [bad]) for _, _, bad in jobs])
            sec = (time.time() - t0) / max(len(jobs), 1)
            full_true = ts.text_score([truth]) if args.full else None
            for kind, rep, bad in jobs:
                d = T.text_delta(ts, [truth], [bad])        # >0: corrupted reads better
                rec = {"page": row["file"], "script": row["script"], "mm": mm, "kind": kind,
                       "delta": d, "prefers_true": d < 0, "tie": d == 0, "sec": sec}
                if args.full and rep == 0:
                    rec["full_delta"] = ts.text_score([bad]) - full_true
                rows.append(rec)
            print(f"[{pi + 1}/{len(pages)}] {row['file']} {mm}mm n={n_true} "
                  f"ocr={ts.ocr_calls} ocr_s={ts.ocr_seconds:.0f} lm_s={ts.lm_seconds:.1f}", flush=True)
    summary = summarize_prefer(rows)
    summary["seconds"] = time.time() - t_all
    summary["protocol"] = vars(args) | {"out": str(args.out)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


def summarize_prefer(rows: list[dict]) -> dict:
    def acc(sel):
        sel = [r for r in sel]
        if not sel:
            return None
        win = sum(r["prefers_true"] for r in sel) / len(sel)
        ties = sum(r["tie"] for r in sel) / len(sel)
        out = {"n": len(sel), "prefers_true": round(win, 3), "ties": round(ties, 3)}
        f = [r for r in sel if "full_delta" in r]
        if f:
            out["full_page_prefers_true"] = round(sum(r["full_delta"] < 0 for r in f) / len(f), 3)
            out["full_n"] = len(f)
        return out
    s = {"all": acc(rows)}
    for key in ("kind", "script", "mm"):
        for v in sorted({r[key] for r in rows}, key=str):
            s[f"{key}={v}"] = acc([r for r in rows if r[key] == v])
    for k in sorted({r["kind"] for r in rows}):
        for sc in sorted({r["script"] for r in rows}):
            s[f"{k}/{sc}"] = acc([r for r in rows if r["kind"] == k and r["script"] == sc])
    return s


# ----------------------------------------------------------------------------- repair

def start_order(truth: list[int], target: float, rng: random.Random, flips: bool) -> list[int]:
    """Inject mixed errors (swaps, misplaced segments, flips) until neighbour accuracy <= target."""
    o = list(truth)
    kinds = ["swap", "segment"] + (["flip"] if flips else [])
    for _ in range(200):
        if neighbour_acc([v // 2 for v in o], [v // 2 for v in truth]) <= target + 1e-9:
            break
        cand = corrupt(o, rng.choice(kinds), rng, [])
        if cand is not None and neighbour_acc([v // 2 for v in cand], [v // 2 for v in truth]) >= target - 0.04:
            o = cand
    return o


def synthetic_L(n_nodes: int, truth: list[int], start: list[int], rng: np.random.Generator,
                fooled: float = 1.0) -> np.ndarray:
    L = rng.normal(-4.0, 1.5, (n_nodes, n_nodes))
    for a, b in zip(truth, truth[1:]):
        L[a, b] = rng.normal(2.0, 1.5)
        L[b ^ 1, a ^ 1] = L[a, b]
    true = set(zip(truth, truth[1:]))
    for a, b in zip(start, start[1:]):
        if (a, b) not in true:
            L[a, b] = rng.normal(2.0, 1.5) + fooled
            L[b ^ 1, a ^ 1] = L[a, b]
    np.fill_diagonal(L, -50)
    for v in range(n_nodes):
        L[v, v ^ 1] = -50
    return L.astype(np.float32)


def repair(args) -> None:
    pages = pick(page_list(args.split), args.pages, args.offset)
    lm = load_lm(args.lm)
    lams = [float(x) for x in args.lam_grid.split(",")]
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    rows = []
    for pi, row in enumerate(pages):
        mm = args.widths[pi % len(args.widths)]
        strips, _ = build_page(row, mm, nrng, None)
        n = len(strips)
        truth = [2 * k for k in range(n)]
        lang = "srp" if row["script"] == "cyrillic" else "srp_latn"
        ts = T.TextScorer(strips, lm, flips=True, lang=lang, band_px=args.band_px, workers=args.workers)
        for target in args.targets:
            start = start_order(truth, target, rng, flips=not args.no_flips)
            L = synthetic_L(2 * n, truth, start, nrng, fooled=args.fooled)
            if args.edge_free:
                L = np.zeros_like(L)
            a0 = neighbour_acc([v // 2 for v in start], [v // 2 for v in truth])
            for lam in lams:
                t0 = time.time()
                c0 = ts.ocr_calls
                chains, log = T.local_search(ts, [start], L, budget=args.budget, lam=lam,
                                             break_logodds=args.break_logodds,
                                             allow_split=args.allow_split, text_focus=not args.no_text_focus)
                pieces = [[v // 2 for v in c] for c in chains]
                a1 = chains_acc(pieces, [v // 2 for v in truth])
                flip_ok = np.mean([v % 2 == 0 for c in chains for v in c])
                rec = {"page": row["file"], "script": row["script"], "mm": mm, "n": n, "target": target,
                       "lam": lam, "start_acc": a0, "end_acc": a1, "flip_ok": float(flip_ok),
                       "chains": len(chains), "moves": len(log.accepted), "evaluated": log.evaluated,
                       "ocr_calls": ts.ocr_calls - c0, "sec": time.time() - t0,
                       "accepted": [{k: (v if not isinstance(v, tuple) else list(v)) for k, v in m.items()}
                                    for m in log.accepted]}
                rows.append(rec)
                print(f"[{pi + 1}/{len(pages)}] {row['file']} {mm}mm n={n} target={target} lam={lam}: "
                      f"{a0:.3f} -> {a1:.3f} moves={len(log.accepted)} eval={log.evaluated} "
                      f"chains={len(chains)} {time.time() - t0:.0f}s", flush=True)
    summary = {}
    for target in args.targets:
        for lam in lams:
            sel = [r for r in rows if r["target"] == target and r["lam"] == lam]
            if sel:
                summary[f"target={target} lam={lam}"] = {
                    "n": len(sel), "start": round(float(np.mean([r["start_acc"] for r in sel])), 4),
                    "end": round(float(np.mean([r["end_acc"] for r in sel])), 4),
                    "perfect": round(float(np.mean([r["end_acc"] == 1.0 for r in sel])), 3),
                    "sec": round(float(np.mean([r["sec"] for r in sel])), 1)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "protocol": vars(args) | {"out": str(args.out)},
                               "rows": rows}, indent=1, default=str))
    print(json.dumps(summary, indent=1))


# ----------------------------------------------------------------------------- examples

def examples(args) -> None:
    """Seam images: true join and a wrong join, with OCR text and join_text_evidence."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pages = pick(page_list(args.split), args.pages, args.offset)
    lm = load_lm(args.lm)
    nrng = np.random.default_rng(args.seed)
    rng = random.Random(args.seed)
    md = ["# Example seams (train pages; text evidence from strip.textsearch)\n"]
    for pi, row in enumerate(pages):
        strips, _ = build_page(row, 4.0, nrng, None)
        n = len(strips)
        truth = [2 * k for k in range(n)]
        lang = "srp" if row["script"] == "cyrillic" else "srp_latn"
        ts = T.TextScorer(strips, lm, flips=True, lang=lang, band_px=args.band_px)
        bad = corrupt(truth, "swap", rng, [])
        p = next(i for i, (a, b) in enumerate(zip(truth, bad)) if a != b)
        L = np.zeros((2 * n, 2 * n), np.float32)
        d_swap = T.text_delta(ts, [truth], [bad])
        md.append(f"## {row['file']}: swapping strips {p} and {p + 1} changes the text score by "
                  f"{d_swap:+.1f} (negative: the true order reads better)\n")
        for name, order, j in [("true", truth, (truth[p], truth[p + 1])), ("swapped", bad, (bad[p - 1], bad[p]))]:
            ev = T.join_text_evidence(ts, [order], j, L, k=0)
            k = order.index(j[1])
            nodes = ts.band_nodes(order, k, k)
            img = T.compose(strips, list(nodes), True)
            crop, _ = T._crop_rows(img)
            crop = cv2.cvtColor(crop[:min(900, crop.shape[0])], cv2.COLOR_GRAY2BGR)
            # mark the seam
            x = sum(ts.width(v) for v in nodes[:list(nodes).index(j[1])])
            crop[:, max(x - 1, 0):x + 1] = (0, 0, 255)
            f = f"{pi:02d}_{row['file'][:-4]}_{name}.png"
            cv2.imwrite(str(out / f), crop)
            md.append(f"## {row['file']} ({row['script']}), {name} seam\n\n![]({f})\n\n"
                      f"text margin vs best alternative: {ev['text_margin']:+.2f} nats "
                      f"(alternative: {ev['best_alternative']}); band fluency {ev['seam_fluency']:.3f} nats/char\n\n"
                      "```\n" + "\n".join(ev["seam_lines"][:12]) + "\n```\n")
    (out / "examples.md").write_text("\n".join(md))
    print("wrote", out / "examples.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prefer", "repair", "examples"):
        p = sub.add_parser(name)
        p.add_argument("--pages", type=int, default=20)
        p.add_argument("--offset", type=int, default=0, help="skip this many pages per script (disjoint sets)")
        p.add_argument("--lm", default="jerteh/gpt2-vrabac")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--band-px", type=int, default=360)
        p.add_argument("--workers", type=int, default=10)
        p.add_argument("--widths", type=float, nargs="+", default=[4.0, 5.0, 6.0])
        p.add_argument("--out", default=f"runs/textsearch/{name}.json")
        p.add_argument("--split", default="train", help="test only for the final report, never for tuning")
    sp = sub.choices["prefer"]
    sp.add_argument("--kinds", nargs="+", default=["swap", "segment", "foreign", "flip"])
    sp.add_argument("--reps", type=int, default=3)
    sp.add_argument("--full", action="store_true", help="also whole-page OCR score (slow)")
    rp = sub.choices["repair"]
    rp.add_argument("--targets", type=float, nargs="+", default=[0.8, 0.9, 0.95])
    rp.add_argument("--lam-grid", default="1")
    rp.add_argument("--budget", type=int, default=300)
    rp.add_argument("--fooled", type=float, default=1.0)
    rp.add_argument("--break-logodds", type=float, default=-2.0)
    rp.add_argument("--edge-free", action="store_true")
    rp.add_argument("--no-flips", action="store_true")
    rp.add_argument("--allow-split", action="store_true", help="let one page become several chains")
    rp.add_argument("--no-text-focus", action="store_true", help="rank weak joins by edge margin only")
    sub.choices["examples"].add_argument("--out-dir", default="runs/textsearch")
    args = ap.parse_args()
    {"prefer": prefer, "repair": repair, "examples": examples}[args.cmd](args)


if __name__ == "__main__":
    main()
