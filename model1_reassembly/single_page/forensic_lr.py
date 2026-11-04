"""Joins as forensic evidence: the calibrated log-likelihood ratio of every candidate
pair, judged the way forensic evaluative reports are (ENFSI guideline; Cllr of
Brümmer and du Preez; Tippett plots).

    uv run --with matplotlib python model1_reassembly/single_page/forensic_lr.py [out.json] [fig dir]
    FIG_LANG=sr ... model1_reassembly/single_page/forensic_lr.py runs/forensic/forensic_lr.json paper/figs/sr

Propositions for an ordered pair (i, j): H1 "j directly follows i on the page",
H2 "it does not". The evidence is the pair's edges; LR = exp(llr), with llr the
EdgeNet log-likelihood ratio calibrated on synthetic pages (prior removed;
compat npz field `llr`). H2 pairs are taken two ways: every other pair in the
pile, and only pairs from the same page (the harder question when the page is
known). Per set:
  cllr       log-likelihood-ratio cost (bits; 0 perfect, 1 = uninformative LR = 1)
  cllr_min   the same after the best monotone recalibration (PAV): discrimination
  cllr_cal   cllr - cllr_min: the part lost to calibration
  mislead    share of H1 pairs with LR < 1 and of H2 pairs with LR > 1, and of H2
             pairs with LR > 100 (strongly misleading)
The EdgeNet calibration answers "this strip or any other in the pile", so it is
not calibrated for the same-page question; `same_page_recal` refits a linear map
of llr for it (logistic regression, classes weighted equally) on D3 alone and
applies it to every set.
Sets: D3 (development), D1 and D2 (held out), the Serbian 4 mm test, and the
duplex test documents front only and with both sides (strip.duplex)."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from strip.contract import GroundTruth
from strip.deep.compat import recalibrate

RAW = os.environ.get("RAW_DIR", "runs/deep/s0tta")       # r2: runs/robust/edgenet/r2_s0
CAL = Path(f"{RAW}/calibration.json")
SETS = [  # name, dataset, compat file, needs recalibration
    ("D3 (dev)", "data/s_cdip", f"{RAW}/s_cdip_raw.npz", True),
    ("D1", "data/s_marques", f"{RAW}/s_marques_raw.npz", True),
    ("D2", "data/s_isri_ocr", f"{RAW}/s_isri_ocr_raw.npz", True),
    ("SR 4 mm", "runs/deep/sr_test_4mm", f"{RAW}/sr_test_4mm_raw.npz", True),
    ("SR duplex, front", "runs/duplex/sr_full_4mm_duplex", "runs/duplex/full_front.npz", False),
    ("SR duplex, both", "runs/duplex/sr_full_4mm_duplex", "runs/duplex/full_duplex.npz", False),
]


def cllr(l1: np.ndarray, l2: np.ndarray) -> float:
    """Natural-log LLRs of H1 and H2 trials -> Cllr in bits."""
    return float(0.5 * (np.logaddexp(0, -l1).mean() + np.logaddexp(0, l2).mean()) / np.log(2))


def cllr_min(l1: np.ndarray, l2: np.ndarray) -> float:
    x = np.concatenate([l1, l2])
    y = np.concatenate([np.ones(len(l1)), np.zeros(len(l2))])
    w = np.where(y == 1, 0.5 / len(l1), 0.5 / len(l2))              # equal class weight: LLR = logit(p)
    p = IsotonicRegression(out_of_bounds="clip").fit(x, y, sample_weight=w).predict(x)
    p = np.clip(p, 1e-9, 1 - 1e-9)
    # with equal class weights the PAV posterior odds are the likelihood ratio
    llr = np.log(p / (1 - p))
    return cllr(llr[y == 1], llr[y == 0])


def trials(ds: Path, llr: np.ndarray, ids: list[str]):
    gt = GroundTruth.load(ds / "ground_truth.json")
    pos = {p: k for k, p in enumerate(ids)}
    I, J, same = [], [], np.zeros(llr.shape, bool)
    for pg in gt.pages.values():
        s = [pos[x] for x in pg.strip_ids if x is not None and x in pos]
        I += s[:-1]; J += s[1:]
        same[np.ix_(s, s)] = True
    h1 = np.zeros(llr.shape, bool)
    h1[I, J] = True
    off = ~np.eye(len(llr), dtype=bool)
    return llr[h1], llr[off & ~h1], llr[off & ~h1 & same]


def summary(l1, l2) -> dict:
    c, cm = cllr(l1, l2), cllr_min(l1, l2)
    return {"n_h1": int(len(l1)), "n_h2": int(len(l2)), "cllr": round(c, 4), "cllr_min": round(cm, 4),
            "cllr_cal": round(c - cm, 4), "h1_lr_below_1": round(float((l1 < 0).mean()), 4),
            "h2_lr_above_1": round(float((l2 > 0).mean()), 5),
            "h2_lr_above_100": round(float((l2 > np.log(100)).mean()), 6),
            "h1_median_log10_lr": round(float(np.median(l1) / np.log(10)), 2)}


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/forensic/forensic_lr.json")
    figdir = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    res, curves, page = {"calibration": str(CAL), "note": __doc__.split("\n\n")[1]}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, ds, npz, recal in SETS:
            if not Path(npz).exists() or (RAW != "runs/deep/s0tta" and not recal):
                print(f"skip {name}: no scores for this model", flush=True)
                continue
            if recal:
                cal = Path(tmp) / Path(npz).name
                recalibrate(Path(npz), cal, CAL)
                npz = cal
            z = np.load(npz)
            if bool(z["flips"]):
                raise ValueError(f"{name}: orientation-unknown files are not handled here")
            llr = z["llr"].astype(np.float64)
            l1, l2_all, l2_page = trials(Path(ds), llr, [str(x) for x in z["ids"]])
            res[name] = {"pile": summary(l1, l2_all), "same_page": summary(l1, l2_page)}
            page[name] = (l1, l2_page)
    from sklearn.linear_model import LogisticRegression
    l1, l2 = page["D3 (dev)"]
    lr = LogisticRegression(C=1e6, class_weight="balanced").fit(
        np.r_[l1, l2][:, None], np.r_[np.ones(len(l1)), np.zeros(len(l2))])
    a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])
    res["same_page_map"] = {"a": round(a, 4), "b": round(b, 4), "fitted_on": "D3 (dev)"}
    for name, (l1, l2) in page.items():
        res[name]["same_page_recal"] = summary(a * l1 + b, a * l2 + b)
        curves[name] = (a * l1 + b, a * l2 + b)
        print(name, json.dumps(res[name]), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    if figdir:
        tippett(curves, figdir)


def tippett(curves: dict, figdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sr = os.environ.get("FIG_LANG") == "sr"
    BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    x = np.linspace(-8, 8, 401)
    for name, color in [("D1", BLUE), ("D2", ORANGE), ("SR duplex, both", AQUA)]:
        if name not in curves:
            continue
        l1, l2 = (v / np.log(10) for v in curves[name])
        label = {"SR duplex, both": "SR obe strane" if sr else "SR both sides"}.get(name, name)
        ax.plot(x, [(l1 >= t).mean() for t in x], color=color, label=f"{label}, H1")
        ax.plot(x, [(l2 >= t).mean() for t in x], color=color, linestyle=(0, (3, 2)), label=f"{label}, H2")
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel("log$_{10}$ LR")
    ax.set_ylabel("udeo sa LR $\\geq$ x" if sr else "proportion with LR $\\geq$ x")
    ax.set_xlim(-8, 8); ax.set_ylim(0, 1.02)
    if sr:                                                         # decimal comma, as in the Serbian text
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / "tippett.pdf")


if __name__ == "__main__":
    main()
