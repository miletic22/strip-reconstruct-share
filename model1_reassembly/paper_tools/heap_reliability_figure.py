"""Reliability of the heap join probabilities on the fresh blind heaps, joins between two inked edges
and joins with a blank edge (paper, Fig. "heap reliability").

    uv run --with matplotlib python model1_reassembly/paper_tools/heap_reliability_figure.py \
        model1_reassembly/results/fresh_docs_review.json paper/figs/heap_reliability.pdf [--sr paper/figs/sr/heap_reliability.pdf]

Bins of fresh_docs/review_analyses.py (15 equal-width) with at least 50 joins."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {"en": ("two inked edges", "a blank edge", "stated probability", "observed precision"),
          "sr": ("dve ivice s mastilom", "prazna ivica", "navedena verovatnoća", "uočena preciznost")}


def draw(o: dict, out: Path, lang: str) -> None:
    ink, blank, xl, yl = LABELS[lang]
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--")
    for key, lab, mk, col in (("calibration_inked", ink, "o", "#1f6fb2"), ("calibration_blank_edge", lab_b := blank, "s", "#c0392b")):
        bins = [b for b in o[key]["bins"] if b["n"] >= 50]
        ax.plot([b["mean_p"] for b in bins], [b["precision"] for b in bins], marker=mk, ms=3.5, lw=1, color=col,
                label=f"{lab} (n={o[key]['n']:,})".replace(",", "." if lang == "sr" else ","))
    ax.set_xlim(0, 1.02), ax.set_ylim(0, 1.02)
    ax.set_xlabel(xl, fontsize=8), ax.set_ylabel(yl, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout(pad=0.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


def main():
    o = json.loads(Path(sys.argv[1]).read_text())["overall"]
    draw(o, Path(sys.argv[2]), "en")
    if "--sr" in sys.argv:
        draw(o, Path(sys.argv[sys.argv.index("--sr") + 1]), "sr")


if __name__ == "__main__":
    main()
