"""Figure of the nine blind-test shredder settings: the same place on one page, three neighbouring
strips as scanned, under each setting (paper appendix, section F).

    uv run --with matplotlib python model1_reassembly/paper_tools/fresh_settings_figure.py data/sr_fresh/shredded paper/figs/fresh_settings.pdf \
        [--page fr_e5cacfab_p6/p0] [--strip 26] [--width 520]

Reads each setting's shredded set (fresh_<setting>/ground_truth.json and pieces/): the strips with
strip_index k-1, k, k+1 of the page, turned back upright where the set turned them, are stacked in
page order with a small gap, and the same window along the strip is cut from each. The window is
chosen on the tuned set where the three strips hold the most ink."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ORDER = ["tuned", "low", "high", "n1", "n2", "n3", "m0", "m1", "m2"]
LABEL = {"tuned": "tuned (×1)", "low": "low (×½)", "high": "high (×2)"}


def strips(root: Path, setting: str, page: str, k: int) -> list[np.ndarray]:
    d = root / f"fresh_{setting}"
    g = json.loads((d / "ground_truth.json").read_text())
    by_index = {p["strip_index"]: (pid, p["flipped"]) for pid, p in g["pieces"].items() if p["page_id"] == page}
    out = []
    for i in (k - 1, k, k + 1):
        pid, flipped = by_index[i]
        im = Image.open(d / "pieces" / f"{pid}.jpg").convert("RGB")
        if flipped:
            im = im.rotate(180)
        out.append(np.asarray(im))
    return out


def paper(s: np.ndarray) -> np.ndarray:
    """Paper (not the blue scanner backing) per pixel."""
    r, b = s[..., 0].astype(int), s[..., 2].astype(int)
    return b - r < 40


def stack(ss: list[np.ndarray], x0: int, width: int, height: int, gap: int = 6) -> np.ndarray:
    """Each strip's window cut to the rows around its paper (centred, `height` rows), stacked."""
    rows = []
    for s in ss:
        w = s[:, x0:x0 + width]
        if w.shape[1] < width:
            w = np.pad(w, ((0, 0), (0, width - w.shape[1]), (0, 0)), constant_values=255)
        ys = np.nonzero(paper(w).mean(axis=1) > 0.2)[0]
        c = (ys[0] + ys[-1]) // 2 if len(ys) else w.shape[0] // 2
        top = max(0, min(c - height // 2, w.shape[0] - height))
        w = w[top:top + height]
        if w.shape[0] < height:
            w = np.pad(w, ((0, height - w.shape[0]), (0, 0), (0, 0)), mode="edge")
        rows += [w, np.full((gap, width, 3), 255, np.uint8)]
    return np.concatenate(rows[:-1])


def window(ss: list[np.ndarray], width: int) -> int:
    """Start of the window where the least-inked of the three strips has the most dark pixels."""
    n = min(s.shape[1] for s in ss)
    dark = np.stack([((s[:, :n].mean(axis=2) < 110) & paper(s[:, :n])).sum(axis=0) for s in ss])
    dark[:, :400] = dark[:, n - 400:] = 0              # not the ragged strip ends
    c = np.cumsum(np.pad(dark, ((0, 0), (1, 0))), axis=1)
    score = (c[:, width:] - c[:, :-width]).min(axis=0)
    return int(np.argmax(score))


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    page, k, width = opt("--page", "fr_e5cacfab_p6/p0"), int(opt("--strip", 26)), int(opt("--width", 520))
    x0 = window(strips(root, "tuned", page, k), width)
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 4.6))
    for ax, s in zip(axes.ravel(), ORDER):
        ax.imshow(stack(strips(root, s, page, k), x0, width, 110), interpolation="lanczos")
        ax.set_title(LABEL.get(s, s), fontsize=9, family="monospace")
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"{out}: page {page}, strips {k - 1}-{k + 1}, x {x0}-{x0 + width} px")


if __name__ == "__main__":
    main()
