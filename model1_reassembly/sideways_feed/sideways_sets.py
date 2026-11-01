"""Sideways-fed dev set and test set B (model1_reassembly/docs/sideways_protocol.md).

    uv run python model1_reassembly/sideways_feed/sideways_sets.py

dev    runs/deep/sr_dev_sideways     51 training-side pages of the 20 held-out validation documents
test B runs/deep/sr_testB_sideways   157 pages of the held-out test documents not in test set A
Both: the paper's 4 mm test settings (runs/deep/sr_test_4mm/generator_params.json), pages
turned 90 degrees before shredding."""
import hashlib
import json
from dataclasses import fields
from pathlib import Path

import pymupdf

from strip.shredder import Params, shred

BASE = Path("runs/deep/sr_test_4mm")


def doc(f: Path) -> str:
    return f.name.rsplit("_p", 1)[0]


def make(srcs: list[Path], out: Path, seed: int) -> None:
    g = json.loads((BASE / "generator_params.json").read_text())
    pdf_dir = out.parent / (out.name + "_pdfs")
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdfs = []
    for src in srcs:
        d = pymupdf.open(src)
        for page in d:
            page.set_rotation((page.rotation + 90) % 360)
        d.save(pdf_dir / src.name)
        pdfs.append(pdf_dir / src.name)
    p = Params(**{k: v for k, v in g.items() if k in {f.name for f in fields(Params)}})
    p.seed = seed
    gt = shred(pdfs, out, p, 8, "none")
    print(f"{len(pdfs)} pages ({len({doc(f) for f in srcs})} documents) -> {len(gt.pieces)} pieces in {out}")


def main() -> None:
    dev = [f for f in sorted(Path("data/sr_gov_pdfs/train").glob("*.pdf"))
           if int(hashlib.sha1(doc(f).encode()).hexdigest(), 16) % 1000 / 1000 < 0.12]
    make(dev, Path("runs/deep/sr_dev_sideways"), 77)
    seen = {Path(p).name for p in json.loads((BASE / "generator_params.json").read_text())["pdfs"]}
    test_b = [f for f in sorted(Path("data/sr_pile10k_pdfs").glob("*.pdf")) if f.name not in seen]
    make(test_b, Path("runs/deep/sr_testB_sideways"), 202)


if __name__ == "__main__":
    main()
