"""Sideways sets under the edge-calibrated simulator (model1_reassembly/docs/sideways_protocol.md, amendment 1).

    uv run python model1_reassembly/sideways_feed/sideways_sets_v2.py

The paper's 4 mm test settings with the tear-line settings chosen by
model1_reassembly/physical_tests/tune_tear.py (best loss in runs/physical/tear_grid.json, which matches
real D2/D3 cut edges), pages turned 90 degrees before shredding:
  dev2    runs/deep/sr_dev_sideways_v2     the 51 dev pages (validation-split training-side documents)
  train2  runs/deep/sr_train_sideways_v2   240 pages of the other training-side documents (contour fit)
  test C  runs/deep/sr_testC_sideways_v2   150 unused text pages of the held-out test documents
                                           (not in test set A or B), at most 15 per document
Test C pages: sr_gov.judge text pages without tables, as data/sr_pile10k_pdfs, whose text
does not repeat a training page.

    uv run python model1_reassembly/sideways_feed/sideways_sets_v2.py C <out> --seed N --spread S

Test C again: the same 105 pages in the same order (from runs/deep/sr_testC_sideways_v2's
generator_params.json, unturned copies in data/sr_testC_pdfs), with its own seed and per-page
spread (strip.shredder --param-spread). Refuses to write over an existing set."""
import csv
import hashlib
import json
import random
import sys
from dataclasses import fields
from pathlib import Path

import pymupdf

from strip.datasets.sr_gov import judge, page_stats, raw_name, table_like, text_key
from strip.shredder import Params, shred

BASE = Path("runs/deep/sr_test_4mm")
RAW = Path("data/external/sr_gov/raw")


def doc(f: Path) -> str:
    return f.name.rsplit("_p", 1)[0]


def params(seed: int, spread: float = 0.0) -> Params:
    g = json.loads((BASE / "generator_params.json").read_text())
    p = Params(**{k: v for k, v in g.items() if k in {f.name for f in fields(Params)}})
    best = min(json.loads(Path("runs/physical/tear_grid.json").read_text())["grid"], key=lambda r: r["loss"])
    for k, v in best["params"].items():
        setattr(p, k, v)
    p.seed = seed
    p.param_spread = spread
    return p


def make(srcs: list[Path], out: Path, seed: int, spread: float = 0.0) -> None:
    pdf_dir = out.parent / (out.name + "_pdfs")
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdfs = []
    for src in srcs:
        d = pymupdf.open(src)
        for page in d:
            page.set_rotation((page.rotation + 90) % 360)
        d.save(pdf_dir / src.name)
        pdfs.append(pdf_dir / src.name)
    gt = shred(pdfs, out, params(seed, spread), 8, "none")
    print(f"{len(pdfs)} pages ({len({doc(f) for f in srcs})} documents) -> {len(gt.pieces)} pieces in {out}", flush=True)


def test_c_pages(n: int = 150, per_doc: int = 15) -> list[Path]:
    rows = list(csv.DictReader(open("data/sr_gov_pdfs/sources.csv")))
    train_keys = set()
    for r in rows:
        if r["split"] == "train":
            p = RAW / raw_name(r["source_url"])
            if p.exists():
                train_keys.add(text_key(pymupdf.open(p)[int(r["page"]) - 1].get_text()))
    used = {Path(p).stem for p in json.loads((BASE / "generator_params.json").read_text())["pdfs"]}
    used |= {f.stem for f in Path("data/sr_pile10k_pdfs").glob("*.pdf")}
    test_docs = sorted({(r["source_url"], r["file"].rsplit("_p", 1)[0]) for r in rows if r["split"] == "test"})
    cands, seen = {}, set(train_keys)
    for url, stem in test_docs:
        path = RAW / raw_name(url)
        if not path.exists():
            continue
        for i, page in enumerate(pymupdf.open(path)):
            s = page_stats(page)
            key = text_key(page.get_text())
            if f"{stem}_p{i + 1}" in used or not judge(s)[0] or table_like(s) or key in seen:
                continue
            seen.add(key)
            cands.setdefault(stem, []).append((path, i))
    rng = random.Random(31)
    chosen = []
    for stem in sorted(cands):
        pages = cands[stem][:]
        rng.shuffle(pages)
        chosen += [(stem, p, i) for p, i in pages[:per_doc]]
    rng.shuffle(chosen)
    out_dir = Path("data/sr_testC_pdfs")
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for stem, path, i in chosen[:n]:
        f = out_dir / f"{stem}_p{i + 1}.pdf"
        if not f.exists():
            single = pymupdf.open()
            single.insert_pdf(pymupdf.open(path), from_page=i, to_page=i)
            single.save(f)
        files.append(f)
    return files


def main() -> None:
    if sys.argv[1:2] == ["C"]:
        out = Path(sys.argv[2])
        opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
        assert not out.exists() and not (out.parent / (out.name + "_pdfs")).exists(), f"{out} exists"
        v2 = json.loads(Path("runs/deep/sr_testC_sideways_v2/generator_params.json").read_text())["pdfs"]
        make([Path("data/sr_testC_pdfs") / Path(f).name for f in v2], out, int(opt("--seed", 303)), float(opt("--spread", 0)))
        return
    train = sorted(Path("data/sr_gov_pdfs/train").glob("*.pdf"))
    val = [f for f in train if int(hashlib.sha1(doc(f).encode()).hexdigest(), 16) % 1000 / 1000 < 0.12]
    rest = [f for f in train if f not in val]
    make(val, Path("runs/deep/sr_dev_sideways_v2"), 77)
    make(random.Random(5).sample(rest, 240), Path("runs/deep/sr_train_sideways_v2"), 13)
    make(test_c_pages(), Path("runs/deep/sr_testC_sideways_v2"), 303)


if __name__ == "__main__":
    main()
