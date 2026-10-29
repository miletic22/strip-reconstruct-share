"""A 10,000-strip mixed pile of held-out Serbian pages, for the large-pile pipeline.

Pages: other pages of the 25 test documents (split by document, so no page of
these documents was ever seen in training), text pages only (sr_gov.judge, no
tables), at most PER_DOC pages per document, pages whose text repeats a train
page or another chosen page left out. Pages are taken in a seeded random order
until the pile reaches about TARGET strips.

Simulator: runs/deep/sr_test_4mm/generator_params.json (the paper's test
conditions), with blank strips kept and half the strips turned upside down, as
a real pile would be. usage: make_pile.py [out] [target]"""
import csv, json, random, sys
from collections import defaultdict
from dataclasses import fields
from pathlib import Path

import pymupdf

from strip.datasets.sr_gov import judge, page_stats, raw_name, table_like, text_key
from strip.shredder import Params, shred

PER_DOC, SEED = 20, 7
RAW = Path("data/external/sr_gov/raw")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/sr_pile10k")
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
    rows = list(csv.DictReader(open("data/sr_gov_pdfs/sources.csv")))
    train_keys = set()
    for r in rows:
        if r["split"] == "train":
            p = RAW / raw_name(r["source_url"])
            if p.exists():
                train_keys.add(text_key(pymupdf.open(p)[int(r["page"]) - 1].get_text()))
    test_docs = sorted({(r["source_url"], r["file"].rsplit("_p", 1)[0]) for r in rows if r["split"] == "test"})
    cands = defaultdict(list)
    for url, stem in test_docs:
        path = RAW / raw_name(url)
        if not path.exists():
            continue
        doc = pymupdf.open(path)
        for i, page in enumerate(doc):
            s = page_stats(page)
            if judge(s)[0] and not table_like(s):
                cands[stem].append((path, i))
    rng = random.Random(SEED)
    chosen, seen = [], set(train_keys)
    for stem in sorted(cands):
        pages = cands[stem][:]
        rng.shuffle(pages)
        kept = 0
        for path, i in pages:
            key = text_key(pymupdf.open(path)[i].get_text())
            if key in seen or kept >= PER_DOC:
                continue
            seen.add(key)
            chosen.append((stem, path, i))
            kept += 1
    rng.shuffle(chosen)
    pdf_dir = out.parent / (out.name + "_pdfs")
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdfs, est = [], 0
    for stem, path, i in chosen:              # about 52 strips per A4 page at 4 mm
        if est >= target:
            break
        f = pdf_dir / f"{stem}_p{i + 1}.pdf"
        if not f.exists():
            single = pymupdf.open()
            single.insert_pdf(pymupdf.open(path), from_page=i, to_page=i)
            single.save(f)
        pdfs.append(f)
        est += 52
    test = json.loads(Path("runs/deep/sr_test_4mm/generator_params.json").read_text())
    names = {f.name for f in fields(Params)}
    p = Params(**{k: v for k, v in test.items() if k in names})
    for k, v in dict(fray_var=0.0, edge_var=0.0, edge_yellow=0.0, white_gain=1.0, paper_tint=1.0).items():
        setattr(p, k, v)
    p.seed, p.flip_prob, p.drop_blank = 2024, 0.5, False
    gt = shred(pdfs, out, p, 8, "none")
    docs = len({f.name.rsplit("_p", 1)[0] for f in pdfs})
    print(f"{len(pdfs)} pages from {docs} held-out documents -> {len(gt.pieces)} pieces in {out}")


if __name__ == "__main__":
    main()
