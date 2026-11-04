"""Figures for paper/ from the result files under runs/ (nothing typed in by hand).

usage: uv run --with matplotlib python model1_reassembly/paper_tools/paper_figures.py paper/figs [figure ...]
"""
import json
import os
import re
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/figs")
SR = os.environ.get("FIG_LANG") == "sr"                      # Serbian labels for paper/full/sr_main.tex and sr_dodatak.tex
L = (lambda en, sr: sr if SR else en)
OUT.mkdir(parents=True, exist_ok=True)
# Validated categorical slots (light mode): blue, orange, aqua
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
W1 = 3.45   # IEEE column width, inches


def training():
    steps, loss, vs, vt = [], [], [], []
    log = os.environ.get("TRAIN_LOG", "runs/robust/logs/train_edgenet_r2_s0.log")   # the current model (r2, seed 0)
    for line in Path(log).read_text().splitlines():
        m = re.search(r"step (\d+) loss ([\d.]+)", line)
        if m:
            steps.append(int(m[1])); loss.append(float(m[2]))
        m = re.search(r"same_page_top1': ([\d.]+)", line)
        if m and steps:
            vs.append(steps[-1]); vt.append(100 * float(m[1]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(W1, 1.35))
    a.plot(steps, loss, color=BLUE)
    a.set_xlabel(L("training step", "korak obučavanja")); a.set_ylabel(L("InfoNCE loss", "funkcija greške")); a.set_title(L("(a) loss", "(a) funkcija greške"))
    b.plot(vs, vt, color=BLUE, marker="o", markersize=3.5)
    b.set_xlabel(L("training step", "korak obučavanja")); b.set_ylabel(L("top-1 (%)", "prvi izbor (%)")); b.set_title(L("(b) synthetic val. top-1", "(b) prvi izbor, validacija"))
    for ax in (a, b):
        ax.set_xticks([0, 2000, 4000, 6000]); ax.set_xticklabels(["0", "2k", "4k", "6k"])
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "training.pdf")


def solver_curve():
    """Mixed-pile neighbour accuracy against dataset-wide compatibility top-1:
    synthetic sweep (lines) and the real/simulated sets with learned scores (dots)."""
    rows = json.load(open("runs/global_solve/synth_study.json"))
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    for method, color, label in [("tsp", BLUE, L("TSP (LKH), synthetic", "TSP (LKH), sintetički")), ("greedy", ORANGE, L("greedy, synthetic", "pohlepno, sintetički"))]:
        r = sorted([x for x in rows if x["ds"] == "s_cdip" and x["tail"] == "geometric" and x["method"] == method],
                   key=lambda x: x["top1"])
        ax.plot([100 * x["top1"] for x in r], [100 * x["nb"] for x in r], color=color, label=label)
    bench = json.load(open("runs/global_solve/bench_learned.json"))
    bench_sr = json.load(open("runs/global_solve/bench_learned_sr.json"))
    # label offsets (points) chosen so labels sit clear of the lines and each other
    pts = [("D1", bench["s_marques"], (-14, 3)), ("D2", bench["s_isri_ocr"], (-14, 3)),
           ("D3", bench["s_cdip"], (5, -9)), ("SR-4mm", bench["sr_test_4mm"], (4, -10))]
    for name, v, off in pts:
        x, y = 100 * v["top1"], 100 * v["tsp"]["nocut"]["nb"]
        ax.scatter([x], [y], s=28, color=INK, edgecolor="white", linewidth=1.2, zorder=5)
        ax.annotate(name, (x, y), xytext=off, textcoords="offset points", fontsize=6.5, color=INK)
    ax.axhline(95, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.text(46, 95.8, "95%", fontsize=6.5, color=MUTED)
    ax.set_xlabel(L("compatibility top-1, whole pile (%)", "prvi izbor, cela gomila (%)")); ax.set_ylabel(L("neighbour accuracy, mixed pile (%)", "tačni spojevi, izmešana gomila (%)"))
    ax.set_xlim(45, 101); ax.set_ylim(50, 101)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(OUT / "solver_curve.pdf")


def reliability():
    p = json.load(open(os.environ.get("POSTERIOR", "runs/global_solve/posterior_r2.json")))   # r2: posterior_learned.py ... r2
    T = p.get("T_star", 0.5)
    fig, ax = plt.subplots(figsize=(W1 * 0.62, 1.95))
    ax.plot([0, 100], [0, 100], color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    for key, name, color, mk in [("s_marques", "D1", BLUE, "o"), ("s_isri_ocr", "D2", ORANGE, "s")]:
        d = p[key][f"mcmc_T{T}"]
        bins = [b for b in d["bins"] if b["n"] >= 3]
        ax.plot([100 * b["conf"] for b in bins], [100 * b["acc"] for b in bins], color=color, marker=mk,
                markersize=4, label=f"{name} (ECE {100 * d['ece']:.1f}%)".replace(".", "," if SR else "."))
    ax.set_xlabel(L("predicted join probability (%)", "predviđena verovatnoća (%)")); ax.set_ylabel(L("observed accuracy (%)", "stvarna tačnost (%)"))
    ax.set_xlim(0, 102); ax.set_ylim(0, 102)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(OUT / "reliability.pdf")


def example():
    for i in (0, 1):
        src = Path(f"demo2/data/example/{i}.jpg")
        if src.exists():
            shutil.copy(src, OUT / f"seam_{i}.jpg")


def usability():
    """Single-page accuracy as one condition varies (runs/usability/map.json, model1_reassembly/single_page/usability_map.py)."""
    m = json.load(open("runs/usability/map.json"))
    panels = [("font", L("font size (pt)", "veličina slova (pt)")), ("width", L("strip width (mm)", "širina trake (mm)")),
              ("dpi", L("scan resolution (dpi)", "rezolucija skena (dpi)")), ("jpeg", L("JPEG quality", "JPEG kvalitet"))]
    LO = 80                                                       # every point but the 2 mm strip is above this
    fig, axes = plt.subplots(2, 2, figsize=(W1, 2.4), sharey=True)
    for ax, (key, label) in zip(axes.flat, panels):
        xs = sorted(int(k.split("_")[1]) for k in m if k.startswith(key + "_"))
        ys = [m[f"{key}_{x}"]["single"] for x in xs]
        ax.plot(xs, [max(y, LO) for y in ys], color=BLUE, marker="o", markersize=3.5, clip_on=False)
        for x, y in zip(xs, ys):                                  # below the axis: drawn on it, value written
            if y < LO:
                ax.plot([x], [LO], marker="v", color=BLUE, markersize=5, clip_on=False)
                ax.annotate(f"{y:.0f}", (x, LO), xytext=(4, 2), textcoords="offset points", fontsize=7, color=INK)
        ax.set_xlabel(label); ax.set_ylim(LO, 100.5); ax.set_yticks(range(LO, 101, 5)); ax.set_xticks([x for x in xs if key != "font" or x % 2 == 0])
        if key == "jpeg":
            ax.invert_xaxis()
    for ax in axes[:, 0]:
        ax.set_ylabel(L("accuracy (%)", "tačnost (%)"))
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.6)
    fig.savefig(OUT / "usability.pdf")


FIGS = {f.__name__: f for f in (training, solver_curve, reliability, example, usability)}
for name in sys.argv[2:] or FIGS:
    FIGS[name]()
print("figures in", OUT, sorted(p.name for p in OUT.iterdir()))
