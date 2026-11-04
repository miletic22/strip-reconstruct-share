"""Appendix figure: one real Serbian page, its simulated strips (clean and damaged),
close-ups of cut edges against real shredder strips, and the pile as scanned.

Everything is read from the datasets (ground truth gives the true order, damage
labels and torn-strip fragments); nothing is drawn by hand.

usage: uv run --with matplotlib python model1_reassembly/paper_tools/paper_appendix.py paper/figs/appendix_sim.pdf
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
import pymupdf

PAGE = "parl_973d4744_p14/p0"          # a law (National Assembly): official acts are not copyrighted
PDF = Path("data/sr_gov_pdfs/test/parl_973d4744_p14.pdf")
CLEAN, DAMAGED, D3 = Path("data/shred_sr_test"), Path("data/shred_sr_test_damaged"), Path("data/s_cdip")
GAP_RGB = np.array([226, 224, 218], np.uint8)     # neutral ground between strips
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/figs/appendix_sim.pdf")
SR = os.environ.get("FIG_LANG") == "sr"                      # Serbian labels for paper/full/sr_main.tex and sr_dodatak.tex
L = (lambda en, sr: sr if SR else en)
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.5})


def load_upright(ds: Path, pid: str, flipped: bool) -> np.ndarray | None:
    f = ds / "pieces" / f"{pid}.jpg"
    if not f.exists():
        return None
    im = cv2.imread(str(f))[..., ::-1]
    im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)       # pieces are stored turned 90° clockwise
    return cv2.rotate(im, cv2.ROTATE_180) if flipped else im


def paper_only(im: np.ndarray) -> np.ndarray:
    """Replace the coloured scan backing with the neutral ground and crop to the paper."""
    f = im.astype(int)
    backing = ((f[..., 2] - f[..., 0]) > 40) | (f.sum(axis=2) < 60)
    out = im.copy()
    out[backing] = GAP_RGB
    cols = np.where((~backing).sum(axis=0) > 0.2 * im.shape[0])[0]
    return out[:, cols[0]:cols[-1] + 1] if cols.size else out


def compose(ds: Path, page_id: str, gap: int = 2, missing_hatch: bool = False):
    """Strips in true order. Torn strips are drawn as their fragments at their true
    heights; missing strips (if hatched) as an empty hatched column of median width."""
    gt = json.loads((ds / "ground_truth.json").read_text())
    page = gt["pages"][page_id]
    frags = {}
    for v in gt.get("segments", {}).values():
        if v["page_id"] == page_id:
            frags[v["strip_index"]] = v["fragments"]
    # strips can run slightly past the page height (simulated stretch), so the
    # canvas height comes from the pieces themselves
    allparts = []
    for k, pid in enumerate(page["strip_ids"]):
        parts = []
        if k in frags:
            for fr in frags[k]:
                t = gt["pieces"].get(fr["piece_id"])
                im = load_upright(ds, fr["piece_id"], bool(t and t["flipped"]))
                if im is not None:
                    parts.append((int(fr["y0_px"]), paper_only(im)))
        elif pid is not None:
            im = load_upright(ds, pid, gt["pieces"][pid]["flipped"])
            if im is not None:
                parts.append((0, paper_only(im)))
        allparts.append(parts)
    H = max(int(page["height_px"]), max(y0 + p.shape[0] for parts in allparts for y0, p in parts))
    cols, widths = [], []
    for parts in allparts:
        if parts:
            w = max(p.shape[1] for _, p in parts)
            col = np.tile(GAP_RGB, (H, w, 1))
            for y0, p in parts:
                col[y0:y0 + p.shape[0], :p.shape[1]] = p
            widths.append(w)
        else:
            col = None
        cols.append(col)
    wmed = int(np.median(widths))
    strips, xpos, x = [], [], 0
    for col in cols:
        xpos.append(x)
        x += (col.shape[1] if col is not None else wmed) + gap
        if col is None:
            col = np.tile(GAP_RGB, (H, wmed, 1))
            if missing_hatch:
                for y in range(-wmed, H, 18):           # diagonal hatching marks a missing strip
                    cv2.line(col, (0, y), (wmed, y + wmed), (200, 70, 60), 2)
        strips.append(col)
        strips.append(np.tile(GAP_RGB, (H, gap, 1)))
    comp = np.hstack(strips[:-1])
    xpos.append(comp.shape[1] + gap)
    return comp, gt, xpos


def texty_window(img: np.ndarray, h: int) -> int:
    g = img.mean(axis=2)
    ink = ((g < 110).mean(axis=1))
    s = np.convolve(ink, np.ones(h), mode="valid")
    return int(np.argmax(s))


def pair_closeup(ds: Path, page_id: str, k: int, h: int = 150) -> np.ndarray:
    gt = json.loads((ds / "ground_truth.json").read_text())
    ids = [x for x in gt["pages"][page_id]["strip_ids"] if x]
    a = paper_only(load_upright(ds, ids[k], gt["pieces"][ids[k]]["flipped"]))
    b = paper_only(load_upright(ds, ids[k + 1], gt["pieces"][ids[k + 1]]["flipped"]))
    H = min(a.shape[0], b.shape[0])
    both = np.hstack([a[:H], np.tile(GAP_RGB, (H, 3, 1)), b[:H]])
    y = texty_window(both, h)
    return both[y:y + h]


def main():
    with pymupdf.open(PDF) as doc:
        pix = doc[0].get_pixmap(dpi=150, alpha=False)
        page_img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    clean, _, _ = compose(CLEAN, PAGE)
    dmg, gtd, xpos = compose(DAMAGED, PAGE, missing_hatch=True)
    raw_dmg = dmg.copy()

    def context(k: int, y0: int, y1: int) -> np.ndarray:
        """Strip k with three neighbours each side, rows y0..y1, strip k outlined."""
        a, b = xpos[max(0, k - 3)], xpos[min(len(xpos) - 1, k + 4)]
        crop = raw_dmg[max(0, y0):y1, a:b].copy()
        ka, kb = xpos[k] - a, xpos[k + 1] - a - 2
        cv2.rectangle(crop, (ka - 2, 2), (kb + 1, crop.shape[0] - 3), (235, 104, 52), 4)
        return crop

    # Close-ups at a common scale: two neighbouring strips, real vs simulated
    real = pair_closeup(D3, "D010/p0", 20)
    sim = pair_closeup(CLEAN, PAGE, 25)
    # Stamp: look only inside strips labelled as stamped, for clearly blue/violet ink
    stamped = sorted(gtd["pieces"][p]["strip_index"] for p, v in gtd["damage"].items()
                     if "stamp" in v and gtd["pieces"].get(p, {}).get("page_id") == PAGE)
    xa, xb = xpos[stamped[0]], xpos[min(len(xpos) - 1, stamped[-1] + 1)]
    f = raw_dmg[:, xa:xb].astype(int)
    # stamp ink is violet/blue with red and blue both above green; the bluish fringe
    # left by the scan backing at strip edges has little red, so it is excluded
    blue_ink = (f[..., 2] - f[..., 1] > 25) & (f[..., 0] - f[..., 1] > 3) & (f[..., 2] > 120)
    rows = np.convolve(blue_ink.sum(axis=1), np.ones(560), mode="valid")
    sy = int(np.argmax(rows))
    cols = np.where(blue_ink[sy:sy + 560].sum(axis=0) > 2)[0]
    cx = xa + (int(np.median(cols)) if cols.size else (xb - xa) // 2)
    stamp = raw_dmg[sy:sy + 560, max(0, cx - 360):cx + 360]

    # Fold: the folded strip of this page with its neighbours, at the folded end
    fold_pid = next(p for p, v in gtd["damage"].items() if "fold" in v and gtd["pieces"].get(p, {}).get("page_id") == PAGE)
    fold_info = gtd["damage"][fold_pid]["fold"]
    fk = gtd["pieces"][fold_pid]["strip_index"]
    H = raw_dmg.shape[0]
    if "at_px" in fold_info:
        fy0 = int(fold_info["at_px"]) - 250
    else:
        fy0 = 0 if fold_info.get("end") == "start" else H - 500
    fold = context(fk, fy0, fy0 + 500)
    # Torn: a torn strip with its neighbours, around the tear between two fragments
    torn = next(v for v in gtd["segments"].values() if v["page_id"] == PAGE and len(v["fragments"]) >= 2)
    ty = int(torn["fragments"][0]["y1_px"])
    torn_img = context(torn["strip_index"], ty - 250, ty + 250)
    tparts = torn["fragments"]

    # The pile as the solver receives it: raw scans, some upside down, plus junk
    man = json.loads((DAMAGED / "manifest.json").read_text())
    rng = random.Random(4)
    has_file = lambda p: (DAMAGED / "pieces" / f"{p}.jpg").exists()
    junk = [p for p, v in gtd["damage"].items() if "junk" in v and has_file(p)][:2]
    sample = rng.sample([p["id"] for p in man["pieces"]], 56) + junk
    rng.shuffle(sample)
    raws = []
    for pid in sample:
        im = cv2.imread(str(DAMAGED / "pieces" / f"{pid}.jpg"))[..., ::-1]
        im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
        h = 1100
        im = cv2.resize(im, (max(1, int(im.shape[1] * h / im.shape[0])), h))
        raws.append(np.pad(im, ((0, 0), (0, 8), (0, 0)), constant_values=255))
    pile = np.hstack(raws)

    row2 = [real, sim, stamp, fold, torn_img]
    aspects = [im.shape[1] / im.shape[0] for im in row2]
    fig = plt.figure(figsize=(7.16, 7.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.75, 1.45, 1.05], hspace=0.12)
    def show(ax, img, title):
        ax.imshow(img, interpolation="nearest" if img.shape[0] < 700 else "antialiased")
        ax.set_anchor("N")                                        # panels in a row share their top edge
        ax.set_title(title, loc="left", fontsize=7 if SR else 7.5); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    row1 = [page_img, clean, dmg]                                  # widths by aspect: one common height
    top = gs[0, :].subgridspec(1, 3, wspace=0.06, width_ratios=[im.shape[1] / im.shape[0] for im in row1])
    show(fig.add_subplot(top[0]), page_img, L("(a) real page\n(Serbian law, Cyrillic)", "(a) stvarna stranica\n(zakon, ćirilica)"))
    show(fig.add_subplot(top[1]), clean, L("(b) simulated strips,\ntrue order", "(b) simulirane trake,\npravi redosled"))
    show(fig.add_subplot(top[2]), dmg, L("(c) with damage\n(red = missing strip)", "(c) sa oštećenjima\n(crveno = nedostaje)"))
    mid = gs[1].subgridspec(1, 5, width_ratios=aspects, wspace=0.08)
    titles = [L("(d) real cut (D3)", "(d) stvarni\nrez (D3)"), L("(e) simulated", "(e) simulirani\nrez"),
              L("(f) stamp across strips", "(f) pečat\npreko traka"),
              (L("(g) folded end", "(g) presavijen\nkraj") if "at_px" not in fold_info else L("(g) pleat", "(g) nabor")),
              L("(h) torn strip", "(h) pocepana\ntraka")]
    for i, (im, t) in enumerate(zip(row2, titles)):
        show(fig.add_subplot(mid[i]), im, t)
    show(fig.add_subplot(gs[2]), pile, L("(i) the pile as scanned: random order, some upside down, junk pieces included",
                                         "(i) gomila posle skeniranja: nasumičan redosled, neke trake naopako, uz strane komade"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", OUT, "| fold strip", fk, fold_info, "| torn strip", torn["strip_index"], len(tparts), "fragments")


if __name__ == "__main__":
    main()
