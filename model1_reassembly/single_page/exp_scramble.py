"""Does the edge model read language, or only letter shapes?

    uv run python model1_reassembly/single_page/exp_scramble.py build     # runs/scramble/{real,scrambled}/*.pdf
    uv run python model1_reassembly/single_page/exp_scramble.py compare   # after shredding and scoring both sets

Every frozen Serbian test page is re-typeset twice with strip.shredder.relayout and
the same random draw (font, size, margins): once with its own text, once with its
letters shuffled across the page. The shuffle keeps each position's script and case
and the page's exact multiset of letters, digits and punctuation, so glyph
statistics and layout are identical and only words and language are gone. Both sets
are shredded with the Serbian 4 mm benchmark settings and scored by the same model;
`compare` reports per-page paired differences."""
import json
import sys
from pathlib import Path

import numpy as np
import pymupdf

from strip import shredder

OUT = Path("runs/scramble")
TEST = Path("data/sr_gov_pdfs/test")


def script_of(c: str) -> str:
    if c.isdigit():
        return "digit"
    if not c.isalpha():
        return "keep"
    return "cyr" if "Ѐ" <= c <= "ӿ" else "lat"


def scramble(text: str, rng: np.random.Generator) -> str:
    chars = list(text)
    for cls in ("cyr", "lat", "digit"):
        idx = [k for k, c in enumerate(chars) if script_of(c) == cls]
        pool = [chars[k].lower() for k in idx]
        rng.shuffle(pool)
        for k, c in zip(idx, pool):
            chars[k] = c.upper() if chars[k].isupper() else c
    return "".join(chars)


class Scrambled:
    """A page whose text dict is scrambled per block (relayout reads only get_text and drawings)."""

    def __init__(self, page: pymupdf.Page, rng: np.random.Generator):
        self.page, self.rect = page, page.rect
        d = page.get_text("dict")
        for blk in d["blocks"]:
            for ln in blk.get("lines", []):
                for s in ln["spans"]:
                    s["text"] = scramble(s["text"], rng)
        self.d = d

    def get_text(self, kind="text"):
        return self.d if kind == "dict" else self.page.get_text(kind)

    def get_drawings(self):
        return self.page.get_drawings()


def build():
    for v in ("real", "scrambled"):
        (OUT / v).mkdir(parents=True, exist_ok=True)
    for pdf in sorted(TEST.glob("*.pdf")):
        with pymupdf.open(pdf) as doc:
            page = doc[0]
            for v in ("real", "scrambled"):
                rng = np.random.default_rng(int.from_bytes(pdf.stem.encode()[:8].ljust(8, b"0"), "little") % 2**32)
                src = page if v == "real" else Scrambled(page, np.random.default_rng(7))
                shredder.relayout(src, rng).save(OUT / v / pdf.name)
    print("built", len(list((OUT / "real").glob("*.pdf"))), "pages per condition")


def compare():
    from scipy.stats import wilcoxon
    from strip.contract import GroundTruth
    from strip.global_solve import Compat, Settings, single_page_eval
    acc = {}
    for v in ("real", "scrambled"):
        z = np.load(OUT / f"{v}.npz")
        ids = [str(x) for x in z["ids"]]
        L = np.where(np.isfinite(z["L"]), z["L"], -1e4).astype(np.float64)
        gt = GroundTruth.load(OUT / "sets" / v / "ground_truth.json")
        r = single_page_eval(gt, ids, Compat.from_dense(L, False), Settings(method="tsp", time_limit=5.0))
        acc[v] = {k.split("/")[0]: float(x) for k, x in r["per_page"].items()}
    pages = sorted(set(acc["real"]) & set(acc["scrambled"]))
    a = np.array([acc["real"][p] for p in pages]); b = np.array([acc["scrambled"][p] for p in pages])
    d = b - a
    boot = np.random.default_rng(0).choice(d, (5000, len(d))).mean(1)
    res = {"n_pages": len(pages), "real": round(100 * a.mean(), 2), "scrambled": round(100 * b.mean(), 2),
           "diff": round(100 * d.mean(), 2), "diff_ci95": [round(100 * float(np.percentile(boot, q)), 2) for q in (2.5, 97.5)],
           "better_worse_same": [int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())],
           "wilcoxon_p": float(wilcoxon(d[d != 0]).pvalue) if (d != 0).sum() > 5 else None,
           "per_page": {p: [acc["real"][p], acc["scrambled"][p]] for p in pages}}
    for v in ("real", "scrambled"):
        row = next(iter(json.loads((OUT / f"bench_{v}.json").read_text())["rows"].values()))
        res[f"top1_{v}"] = row["standalone"]["same1"]
        res[f"mixed_{v}"] = row["mixed_tsp"]["neighbor_accuracy"]
    (OUT / "compare.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_page"}, indent=1))


if __name__ == "__main__":
    {"build": build, "compare": compare}[sys.argv[1]]()
