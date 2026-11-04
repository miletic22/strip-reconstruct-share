"""Appendix figure: pages reassembled by the trained model and the solver.

For each chosen page, the page's strips are shuffled, scored by the frozen edge
model (runs/compat_r2/<set>.npz, r2; COMPAT_DIR overrides) and ordered by the TSP solver (GTSP when strips may
be upside down). The result is drawn in the solver's order and orientation, and
every seam is marked against ground truth: green correct, red wrong. The joins a
reviewer would check first (smallest score margin) are marked with triangles.

usage: uv run --with matplotlib python model1_reassembly/paper_tools/paper_reconstruct.py paper/figs/appendix_recon.pdf
"""
import json
import os
import random
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from strip.global_solve import tsp_paths

GAP = np.array([226, 224, 218], np.uint8)
OK, BAD, FLAG = (31, 138, 76), (214, 69, 69), (235, 104, 52)
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/figs/appendix_recon.pdf")
SR = os.environ.get("FIG_LANG") == "sr"                      # Serbian labels for paper/full/sr_main.tex and sr_dodatak.tex
L = (lambda en, sr: sr if SR else en)
strips_sr = lambda n: f"{n} " + ("trake" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else "traka")
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.5})
_cache = {}


def compat(name: str):
    if name not in _cache:
        z = np.load(f"{os.environ.get('COMPAT_DIR', 'runs/compat_r2')}/{name}.npz")   # r2 scores
        _cache[name] = ([str(x) for x in z["ids"]], z["L"], bool(z["flips"]))
    return _cache[name]


def scan(ds: Path, pid: str, turn: bool) -> np.ndarray:
    im = cv2.imread(str(ds / "pieces" / f"{pid}.jpg"))[..., ::-1]
    im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return cv2.rotate(im, cv2.ROTATE_180) if turn else im


def paper_only(im: np.ndarray) -> np.ndarray:
    f = im.astype(int)
    backing = ((f[..., 2] - f[..., 0]) > 40) | (f.sum(axis=2) < 60)
    out = im.copy()
    out[backing] = GAP
    cols = np.where((~backing).sum(axis=0) > 0.2 * im.shape[0])[0]
    return out[:, cols[0]:cols[-1] + 1] if cols.size else out


def solve_page(ds: Path, set_name: str, page_id: str):
    """Returns [(piece_id, turned)], per-join correct flags, per-join margins, accuracy."""
    gt = json.loads((ds / "ground_truth.json").read_text())
    truth = [p for p in gt["pages"][page_id]["strip_ids"] if p]
    nxt = dict(zip(truth, truth[1:]))
    ids, L, flips = compat(set_name)
    index = {p: i for i, p in enumerate(ids)}
    pieces = list(truth)
    random.Random(0).shuffle(pieces)                     # the solver never sees the true order
    if flips:
        nodes = [v for p in pieces for v in (2 * index[p], 2 * index[p] + 1)]
    else:
        nodes = [index[p] for p in pieces]
    sub = L[np.ix_(nodes, nodes)].astype(np.float64)
    path = tsp_paths(sub, flips=flips, break_logodds=None, time_limit=5.0)[0]
    if flips:
        seq = [(pieces[v // 2], bool(v % 2)) for v in path]       # odd view = turned 180°
        wrong = sum(t != gt["pieces"][p]["flipped"] for p, t in seq)
        if wrong * 2 > len(seq):                         # the page came out upside down: same
            seq = [(p, not t) for p, t in reversed(seq)]  # contacts, shown upright
            path = [v ^ 1 for v in reversed(path)]
    else:
        seq = [(pieces[v], False) for v in path]
    correct, margins = [], []
    for (a, ta), (b, tb), i, j in zip(seq, seq[1:], path, path[1:]):
        oriented = (ta == gt["pieces"][a]["flipped"]) and (tb == gt["pieces"][b]["flipped"])
        correct.append(nxt.get(a) == b and oriented)
        row = sub[i].copy()
        row[[k for k in range(len(row)) if (k // 2 if flips else k) == (i // 2 if flips else i)]] = -np.inf
        best_other = np.max(np.delete(row, j))
        margins.append(sub[i, j] - best_other)
    # display orientation: as scanned, turned if the solver turned it
    shown = [(p, t != False) for p, t in seq]
    acc = float(np.mean(correct)) if correct else 1.0
    return shown, np.array(correct), np.array(margins), acc


def rectify(im: np.ndarray) -> np.ndarray:
    """Display only: straighten a skewed, bowed strip row by row (each row's paper span
    resampled to the strip's median width), backing replaced by white."""
    f = im.astype(int)
    paper = ~(((f[..., 2] - f[..., 0]) > 40) | (f.sum(axis=2) < 60))
    # close short gaps along each row, so dark ink inside the strip counts as paper
    paper = cv2.morphologyEx(paper.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 25), np.uint8)).astype(bool)
    spans = []
    for y in range(im.shape[0]):
        # longest run of paper pixels: backing visible inside a ragged edge stays out
        d = np.diff(np.concatenate([[0], paper[y].astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        if starts.size and (ends - starts).max() > 3:
            k = int(np.argmax(ends - starts))
            spans.append((starts[k], ends[k] - 1))
        else:
            spans.append(None)
    W = int(np.median([b - a + 1 for a, b in filter(None, spans)]))
    out = np.full((im.shape[0], W, 3), 255, np.uint8)
    for y, sp in enumerate(spans):
        if sp:
            out[y] = cv2.resize(im[y:y + 1, sp[0]:sp[1] + 1], (W, 1))[0]
    return out


def vertical_offset(a: np.ndarray, b: np.ndarray, reach: int = 45, k: int = 4) -> int:
    """Display only: how far b sits below a, from the ink along their touching edges."""
    A, B = 255 - a[:, -k:].mean(axis=(1, 2)), 255 - b[:, :k].mean(axis=(1, 2))
    def score(d):
        lo, hi = max(0, d), min(len(A), len(B) + d)
        return np.dot(A[lo:hi], B[lo - d:hi - d]) / max(1, hi - lo)
    return max(range(-reach, reach + 1), key=score)


def assemble(ds: Path, shown) -> tuple[np.ndarray, list[int]]:
    """The strips in solver order, straightened, aligned and butted together; returns
    the image and each strip's left x."""
    strips = [rectify(scan(ds, p, t)) for p, t in shown]
    off = np.concatenate([[0], np.cumsum([vertical_offset(a, b) for a, b in zip(strips, strips[1:])])])
    off -= off.min()
    H = max(o + s.shape[0] for o, s in zip(off, strips))
    cols = []
    for o, st in zip(off, strips):
        c = np.full((H, st.shape[1], 3), 255, np.uint8)
        c[o:o + st.shape[0]] = st
        cols.append(c)
    xs = list(np.cumsum([0] + [c.shape[1] for c in cols]))
    return np.hstack(cols), xs


def render(ds: Path, shown, correct, margins, scale: float = 0.33, flag_frac: float = 0.1):
    """Reassembled page with seam marks above it: a short bar per seam (green correct,
    red wrong) and a triangle on the lowest-margin joins; red seams also get a thin
    line through the page."""
    full, xs = assemble(ds, shown)
    img = cv2.resize(full, (int(full.shape[1] * scale), int(full.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    band = 24
    canvas = np.full((img.shape[0] + band, img.shape[1], 3), 255, np.uint8)
    canvas[band:] = img
    n_flag = max(1, int(round(flag_frac * len(margins))))
    flagged = set(np.argsort(margins)[:n_flag])
    for k, ok in enumerate(correct):
        sx = int(xs[k + 1] * scale)
        color = OK if ok else BAD
        cv2.rectangle(canvas, (sx - 1, 13), (sx + 1, band - 2), color, -1)
        if not ok:
            cv2.line(canvas, (sx, band), (sx, canvas.shape[0] - 1), BAD, 1)
        if k in flagged:
            cv2.fillPoly(canvas, [np.array([[sx - 5, 1], [sx + 5, 1], [sx, 11]], np.int32)], FLAG)
    return canvas


def closeup(ds: Path, shown, h: int = 520, w: int = 1500) -> np.ndarray:
    """Full-resolution window of the reassembled page where the text is densest."""
    full, _ = assemble(ds, shown)
    ink = (full.mean(axis=2) < 110).astype(float)
    rows = np.convolve(ink.sum(axis=1), np.ones(h), mode="valid")
    y = int(np.argmax(rows))
    return full[y:y + h, :w]


def shuffled_input(ds: Path, page_id: str, scale: float = 0.33):
    gt = json.loads((ds / "ground_truth.json").read_text())
    truth = [p for p in gt["pages"][page_id]["strip_ids"] if p]
    random.Random(0).shuffle(truth)
    strips = [rectify(scan(ds, p, False)) for p in truth]
    H = max(s.shape[0] for s in strips)
    row = []
    for s in strips:
        col = np.full((H, s.shape[1], 3), 255, np.uint8)
        col[:s.shape[0]] = s
        row += [col, np.tile(GAP, (H, 10, 1))]
    img = np.hstack(row[:-1])
    return cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def best_and_worst(ds: Path, set_name: str, min_strips: int = 15):
    gt = json.loads((ds / "ground_truth.json").read_text())
    results = []
    for pid, pg in gt["pages"].items():
        if sum(1 for s in pg["strip_ids"] if s) < min_strips:
            continue
        shown, correct, margins, acc = solve_page(ds, set_name, pid)
        ink = np.mean([gt["pieces"][p].get("ink_fraction", 0) for p, _ in shown])
        results.append((acc, ink, pid, shown, correct, margins))
    perfect = [r for r in results if r[0] == 1.0]
    best = max(perfect, key=lambda r: r[1]) if perfect else max(results, key=lambda r: r[0])
    flawed = [r for r in results if 0.75 <= r[0] < 1.0]
    worst = min(flawed, key=lambda r: r[0]) if flawed else min(results, key=lambda r: r[0])
    return best, worst, results


def is_blank(ds: Path, pid: str) -> bool:
    g = paper_only(scan(ds, pid, False)).mean(axis=2)
    return (g < 120).mean() < 0.002


def page_stats(ds: Path, set_name: str):
    """Per-page accuracy over the whole set, and how many wrong joins touch a blank strip."""
    gt = json.loads((ds / "ground_truth.json").read_text())
    accs, wrong, blank_wrong, inked = [], 0, 0, []
    for pid, pg in gt["pages"].items():
        if sum(1 for s in pg["strip_ids"] if s) < 2:
            continue
        shown, ok, _, acc = solve_page(ds, set_name, pid)
        bl = [is_blank(ds, p) for p, _ in shown]
        accs.append(acc)
        for k, o in enumerate(ok):
            touches = bl[k] or bl[k + 1]
            wrong += not o
            blank_wrong += (not o) and touches
            if not touches:
                inked.append(o)
    return {"mean": float(np.mean(accs)), "sd": float(np.std(accs)), "n_pages": len(accs),
            "wrong": int(wrong), "wrong_touching_blank": int(blank_wrong), "inked_join_acc": float(np.mean(inked))}


def main():
    SRD = Path(os.environ.get("SR_UPRIGHT_DIR", "runs/deep/sr_test_4mm"))   # r2 figure: one-page subsets, runs/compat_r2/fig/*
    SRF = Path(os.environ.get("SR_FLIP_DIR", "data/shred_sr_test"))
    D1, D2 = Path("data/s_marques"), Path("data/s_isri_ocr")
    page = "parl_973d4744_p14/p0"
    sr_shown, sr_ok, sr_m, sr_acc = solve_page(SRD, "sr_test_4mm", page)
    sr_in = shuffled_input(SRD, page)
    sr_out = render(SRD, sr_shown, sr_ok, sr_m)
    fl_shown, fl_ok, fl_m, fl_acc = solve_page(SRF, "shred_sr_test", page)
    fl_out = render(SRF, fl_shown, fl_ok, fl_m)
    stats = {"sr_upright": page_stats(SRD, "sr_test_4mm"), "sr_orientation_unknown": page_stats(SRF, "shred_sr_test")}
    print(json.dumps(stats, indent=1))
    d2_best, d2_worst, d2_all = best_and_worst(D2, "s_isri_ocr")
    d1_best, _, d1_all = best_and_worst(D1, "s_marques")
    print(f"Serbian page acc {sr_acc:.3f} ({sum(~sr_ok)} wrong of {len(sr_ok)}); "
          f"D2 pages {len(d2_all)} mean {np.mean([r[0] for r in d2_all]):.3f}; D1 mean {np.mean([r[0] for r in d1_all]):.3f}")
    pct = lambda a: (f"{100 * a:.0f}" if a in (0.0, 1.0) else f"{100 * a:.1f}").replace(".", "," if SR else ".")
    pages = [
        (sr_in, L(f"(a) input: {len(sr_shown)} inked\nstrips (4 mm, sim.),\nshuffled",
                  f"(a) ulaz: {strips_sr(len(sr_shown))}\nsa mastilom (4 mm,\nsimulirano), izmešane")),
        (sr_out, L(f"(b) reassembled,\nstrips upright:\n{pct(sr_acc)}% correct",
                   f"(b) složeno, trake\nuspravne:\n{pct(sr_acc)}% tačno")),
        (fl_out, L(f"(c) harder sim.,\norientation unknown:\n{pct(fl_acc)}% correct",
                   f"(c) teža simulacija,\norijentacija nepoznata:\n{pct(fl_acc)}% tačno")),
        (render(D2, *d2_worst[3:]), L(f"(d) real shreds,\nEnglish (D2):\n{pct(d2_worst[0])}% correct",
                                      f"(d) stvarne trake,\nengleski (D2):\n{pct(d2_worst[0])}% tačno")),
        (render(D1, *d1_best[3:]), L(f"(e) real shreds,\nPortuguese (D1):\n{pct(d1_best[0])}% correct",
                                     f"(e) stvarne trake,\nportugalski (D1):\n{pct(d1_best[0])}% tačno")),
    ]
    zoom = closeup(SRD, sr_shown, h=430, w=2600)
    zoom = np.repeat(cv2.cvtColor(zoom, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)   # per-strip scanner tint removed for reading
    fig = plt.figure(figsize=(7.16, 5.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.1, 1.0], hspace=0.08)
    top = gs[0].subgridspec(1, 5, width_ratios=[p[0].shape[1] / p[0].shape[0] for p in pages], wspace=0.08)
    def show(ax, img, title):
        ax.imshow(img)
        ax.set_anchor("N")                                        # panels in a row share their top edge
        ax.set_title(title, loc="left", fontsize=6.6)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    for spec, (img, title) in zip(top, pages):
        show(fig.add_subplot(spec), img, title)
    show(fig.add_subplot(gs[1]), zoom, L("(f) close-up of (b) at scan resolution: strips straightened, aligned and shown in grey for display only",
                                         "(f) uvećanje dela (b) u rezoluciji skenera: trake ispravljene, poravnate i u sivom samo radi prikaza"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.02)
    json.dump({"serbian_page": page, "serbian_acc": sr_acc, "orientation_unknown_acc": fl_acc,
               "orientation_unknown_wrong": int((~fl_ok).sum()), "sets": stats,
               "d2_best": d2_best[2], "d2_worst": [d2_worst[2], d2_worst[0]], "d1_best": d1_best[2],
               "d2_mean": float(np.mean([r[0] for r in d2_all])), "d1_mean": float(np.mean([r[0] for r in d1_all]))},
              open(OUT.with_suffix(".json"), "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
