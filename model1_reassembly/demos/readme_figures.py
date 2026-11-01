"""Figures for the README: how the simulator cuts a page and what its damage looks like, and
what goes in and out of Model 1 and Model 2. Writes JPEGs to docs/img/.

Inputs (from the repo root):
- one source PDF page (default: a law from data/sr_gov_pdfs/test, an official material);
- the simulator, run here on that page under several settings (python -m strip.shredder);
- for the pipeline figure: Model 2's frozen-test outputs (runs/stage2/final/frozen_full) and
  the frozen test pile (data release set `stage2_frozen_test`).

usage: uv run --extra stage2 python model1_reassembly/demos/readme_figures.py [--work /tmp/readme_sim]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/img"
PDF = ROOT / "data/sr_gov_pdfs/test/parl_10695bf7_p5.pdf"
FONT = cv2.FONT_HERSHEY_SIMPLEX
VARIANTS = {                                  # name: (title, simulator flags)
    "normal": ("Normal feed: cut across the lines", []),
    "sideways": ("Sideways feed: cut along the lines", ["--sideways-prob", "1"]),
    "stain": ("Stain", ["--stain-prob", "1"]),
    "stamp": ("Stamp and signature", ["--stamp-prob", "1", "--signature-prob", "1"]),
    "wrinkle": ("Wrinkles and creases", ["--wrinkle-prob", "1", "--crease-prob", "1"]),
    "tear": ("Torn and folded strips", ["--tear-prob", "1", "--fold-prob", "1"]),
}


def simulate(work: Path):
    pdf_dir = work / "pdf"; pdf_dir.mkdir(parents=True, exist_ok=True)
    (pdf_dir / PDF.name).write_bytes(PDF.read_bytes())
    for name, (_, flags) in VARIANTS.items():
        if not (work / name / "ground_truth.json").exists():
            subprocess.run([sys.executable, "-m", "strip.shredder", str(pdf_dir), str(work / name), "--preset", "4mm",
                            "--workers", "1", "--seed", "7", "--flip-prob", "0", "--drop-frac", "0", *flags],
                           check=True, cwd=ROOT, stdout=subprocess.DEVNULL)


def paper_crop(img: np.ndarray, rows: bool = False) -> np.ndarray | None:
    """Cut the scanner's blue backing away from one upright strip (columns only, so strips
    stay level with each other; rows too for loose pieces). None for a strip with no paper."""
    b, g, r = (img[..., i].astype(int) for i in range(3))
    paper = ~((b > r + 40) & (b > 90))
    cols = paper.mean(0) > 0.5
    if cols.sum() < 4:
        return None
    x0, x1 = np.argmax(cols), len(cols) - np.argmax(cols[::-1])
    y0, y1 = 0, len(paper)
    if rows:
        rr = paper.mean(1) > 0.3
        y0, y1 = np.argmax(rr), len(rr) - np.argmax(rr[::-1])
    c = img[y0:y1, x0:x1].copy()
    c[~paper[y0:y1, x0:x1]] = 255
    return c


def strips_of(d: Path):
    g = json.loads((d / "ground_truth.json").read_text())
    by = defaultdict(list)
    for k, v in g["pieces"].items():
        by[v["strip_index"]].append(k)
    out = []
    for i in sorted(by):
        ps = [paper_crop(np.ascontiguousarray(np.rot90(cv2.imread(str(d / "pieces" / f"{k}.jpg")), 1)), rows=len(by[i]) > 1)
              for k in by[i]]
        ps = [p for p in ps if p is not None]
        if ps:
            out.append(ps)
    return out


def assemble(strips, gap=1) -> np.ndarray:
    cols = [s[0] for s in strips]                     # first piece of each strip (torn pieces: shown apart)
    h = max(c.shape[0] for c in cols)
    return np.hstack([np.pad(c, ((0, h - c.shape[0]), (gap, gap), (0, 0)), constant_values=255) for c in cols])


def title(img, text, size=1.6, pad=70):
    (w, _), _ = cv2.getTextSize(text, FONT, size, 3)
    size *= min(1.0, (img.shape[1] - 20) / w)                 # shrink to fit the panel
    out = np.pad(img, ((pad, 0), (0, 0), (0, 0)), constant_values=255)
    cv2.putText(out, text, (10, pad - 18), FONT, size, (20, 20, 20), 2 if size < 1 else 3, cv2.LINE_AA)
    return out


def fit_h(img, h):
    return cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)


def row(panels, h, gap=40):
    ps = [fit_h(p, h) for p in panels]
    sep = np.full((h, gap, 3), 255, np.uint8)
    out = ps[0]
    for p in ps[1:]:
        out = np.hstack([out, sep, p])
    return out


def titled_row(items, h, gap=40):
    """Panels scaled to one height, then titled, so every title has the same size."""
    return row([title(fit_h(img, h), text, 1.25, 50) for img, text in items], h + 50, gap)


def save(name, img, width=1800):
    if img.shape[1] > width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / name), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    print(OUT / name, img.shape[1], "x", img.shape[0])


def render_page(dpi=150):
    with pymupdf.open(PDF) as d:
        pix = d[0].get_pixmap(dpi=dpi)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3][..., ::-1].copy()


def fig_cutting(work: Path):
    page = render_page()
    step = 4 / 25.4 * 150
    v, hz = page.copy(), page.copy()
    for x in np.arange(step, page.shape[1], step):
        cv2.line(v, (int(x), 0), (int(x), page.shape[0]), (40, 40, 220), 1)
    for y in np.arange(step, page.shape[0], step):
        cv2.line(hz, (0, int(y)), (page.shape[1], int(y)), (40, 40, 220), 1)
    d = work / "normal" / "pieces"
    raw = [np.ascontiguousarray(np.rot90(cv2.imread(str(p)), 1)) for p in sorted(d.glob("*.jpg"))[:14]]
    hh = max(r.shape[0] for r in raw)
    scan = np.hstack([np.pad(r, ((0, hh - r.shape[0]), (0, 0), (0, 0)), constant_values=255) for r in raw])
    save("sim_cutting.jpg", titled_row([(v, "Normal feed: cuts across the lines"),
                                        (hz, "Sideways feed: cuts along the lines"),
                                        (scan, "What gets scanned: strips on a blue backing")], 850))


def fig_variants(work: Path):
    panels = []
    for name, (t, _) in VARIANTS.items():
        s = strips_of(work / name)
        if name == "tear":                            # torn strips come in pieces: show a few as scanned
            pieces = [p for st in s[len(s) // 3:] for p in st if (p < 128).mean() > 0.01][:36]   # inked pieces, mid-page
            hh = max(p.shape[0] for p in pieces)
            img = np.hstack([np.pad(p, ((0, hh - p.shape[0]), (4, 4), (0, 0)), constant_values=255) for p in pieces])
        else:
            img = assemble(s)
            if name == "sideways":
                img = np.ascontiguousarray(np.rot90(img, -1))
        panels.append((img, t))
    save("sim_variants_a.jpg", titled_row(panels[:3], 850))
    save("sim_variants_b.jpg", titled_row(panels[3:], 850))


def fig_pipeline():
    sys.path[:0] = [str(ROOT / "model2_readable_page" / p) for p in ("page_frame", "core", "pipeline_eval", "line_reader", "gap_filler", "word_correction")]
    from a4_compose import build
    ds, fin = ROOT / "runs/stage2/frozen_test", ROOT / "runs/stage2/final/frozen_full"
    gt = json.loads((ds / "ground_truth.json").read_text())
    prm = json.loads((ds / "generator_params.json").read_text())
    chains = json.loads((fin / "stage1_pages.json").read_text())["chains"]
    name = "g0246"                                    # parl_10695bf7_p5: law page, 89% of words read
    strips = chains[int(name[1:])]
    r = build(ds, {"pages": {name: {"strip_ids": strips}}, "pieces": gt["pieces"]},
              np.load(ROOT / "runs/stage2/frozen_test_compat.npz"), name, prm["dpi"], prm["strip_mm"], 3)
    p1 = cv2.cvtColor(r["compose"], cv2.COLOR_GRAY2BGR) if r["compose"].ndim == 2 else r["compose"]
    p2 = cv2.imread(str(fin / "pages" / f"{name}_red.png"))
    rng = np.random.default_rng(3)
    pile = [p for k in rng.permutation([s for s in strips if s])[:20]
            if (p := paper_crop(np.ascontiguousarray(np.rot90(cv2.imread(str(ds / "pieces" / f"{k}.jpg")), 1)))) is not None][:16]
    hh = max(p.shape[0] for p in pile)
    pile_img = np.hstack([np.pad(p, ((0, hh - p.shape[0]), (10, 10), (0, 0)), constant_values=255) for p in pile])
    save("pipeline.jpg", titled_row([(render_page(300), "Original (for reference)"),
                                     (pile_img, "Input: shuffled strips"),
                                     (p1, "Model 1: strips found and ordered"),
                                     (p2, "Model 2: readable page")], 1000, 50), 2000)
    # the same lines, enlarged
    W0 = p2.shape[1]
    q1 = cv2.resize(p1, (W0, round(p1.shape[0] * W0 / p1.shape[1])), interpolation=cv2.INTER_AREA)
    y0, x0, x1 = 1560, int(0.05 * W0), int(0.70 * W0)
    zb = p2[y0:y0 + 300, x0:x1]
    g = lambda im: cv2.GaussianBlur(255 - cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=.25, fy=.25).astype(np.float32), (0, 0), 1.5)
    _, _, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(g(q1), g(zb), cv2.TM_CCOEFF_NORMED))
    za = q1[my * 4:my * 4 + 300, mx * 4:mx * 4 + (x1 - x0)]
    save("pipeline_zoom.jpg", np.vstack([title(za, "Model 1 output", 1.6, 60), np.full((30, za.shape[1], 3), 255, np.uint8),
                                         title(zb, "Model 2 output (red = ink filled in by the model)", 1.6, 60)]), 1400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(ROOT / "runs/readme_sim"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(a.work)
    simulate(work)
    fig_cutting(work)
    fig_variants(work)
    if (ROOT / "runs/stage2/final/frozen_full").exists():
        fig_pipeline()
    else:
        print("pipeline figure skipped: needs runs/stage2/final/frozen_full (Model 2's frozen-test run)")


if __name__ == "__main__":
    main()
