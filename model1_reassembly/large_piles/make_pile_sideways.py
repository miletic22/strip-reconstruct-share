"""The 10k-pile test, fed sideways, under the edge-calibrated simulator (sideways protocol, amendment 1).

    uv run python model1_reassembly/large_piles/make_pile_sideways.py [out]

Pages: the same 193 held-out test-document pages as data/sr_pile10k (data/sr_pile10k_pdfs),
each turned 90 degrees before shredding. Simulator: the paper's 4 mm test settings with the
tear line tuned to real D2/D3 cut edges (model1_reassembly/archive/sideways_sets_v2.params), blank
strips kept and half the strips turned upside down, as data/sr_pile10k.

    uv run python model1_reassembly/large_piles/make_pile_sideways.py data/sr_devpile_sideways --dev

--dev: the tuning pile instead, from training-side pages already turned (the 51 dev2 pages
and the first 100 train2 pages), seed 3030. Nothing tuned for the pile uses the test pile.

    ... make_pile_sideways.py data/sr_pile_sideways_s06 --seed 6024 --spread 0.6

--seed/--spread (test pile only): another seed and per-page spread (strip.shredder
--param-spread; default 0, as data/sr_pile_sideways). With --spread, an existing out is refused."""

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]
import sys
from pathlib import Path

import pymupdf
from sideways_sets_v2 import params  # noqa: E402

from strip.shredder import shred


def main():
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    out = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else Path("data/sr_pile_sideways")
    if "--dev" in sys.argv:
        pdfs = sorted(Path("runs/deep/sr_dev_sideways_v2_pdfs").glob("*.pdf"))
        pdfs += sorted(Path("runs/deep/sr_train_sideways_v2_pdfs").glob("*.pdf"))[:100]
        p = params(3030)
        p.flip_prob, p.drop_blank = 0.5, False
        gt = shred(pdfs, out, p, 8, "none")
        print(f"{len(pdfs)} pages -> {len(gt.pieces)} pieces in {out}")
        return
    pdf_dir = out.parent / (out.name + "_pdfs")
    if "--spread" in sys.argv:
        assert not out.exists() and not pdf_dir.exists(), f"{out} exists"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdfs = []
    for src in sorted(Path("data/sr_pile10k_pdfs").glob("*.pdf")):
        d = pymupdf.open(src)
        for page in d:
            page.set_rotation((page.rotation + 90) % 360)
        d.save(pdf_dir / src.name)
        pdfs.append(pdf_dir / src.name)
    p = params(int(opt("--seed", 2024)), float(opt("--spread", 0)))
    p.flip_prob, p.drop_blank = 0.5, False
    gt = shred(pdfs, out, p, 8, "none")
    print(f"{len(pdfs)} pages -> {len(gt.pieces)} pieces in {out}")


if __name__ == "__main__":
    main()
