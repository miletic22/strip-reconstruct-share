"""Normal-feed piles under the edge-calibrated simulator (as the sideways piles).

    uv run python model1_reassembly/large_piles/make_pile_normal_v2.py dev    # data/sr_devpile_normal_v2
    uv run python model1_reassembly/large_piles/make_pile_normal_v2.py test   # data/sr_pile_normal_v2

dev:  the dev pile's 151 training-side pages (51 dev2 + the first 100 train2), upright, seed 3031
test: the 193 held-out pages of data/sr_pile10k_pdfs, seed 2025
Both: sideways_sets_v2.params (tear line tuned to real D2/D3 edges), half the strips turned
upside down, blank strips kept. data/sr_pile10k is the same test pages under the original
simulator.

    ... make_pile_normal_v2.py test --out data/sr_pile_normal_s06 --seed 6025 --spread 0.6

--out/--seed/--spread: the same pages with another seed and per-page spread
(strip.shredder --param-spread; default 0, as the piles above). Refuses an existing --out."""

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


def upright(srcs: list[Path], pdf_dir: Path) -> list[Path]:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for src in srcs:
        d = pymupdf.open(src)
        for page in d:
            page.set_rotation((page.rotation - 90) % 360)
        d.save(pdf_dir / src.name)
        out.append(pdf_dir / src.name)
    return out


def main():
    which = sys.argv[1]
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if which == "dev":
        out = Path("data/sr_devpile_normal_v2")
        srcs = sorted(Path("runs/deep/sr_dev_sideways_v2_pdfs").glob("*.pdf"))
        srcs += sorted(Path("runs/deep/sr_train_sideways_v2_pdfs").glob("*.pdf"))[:100]
        pdfs, seed = upright(srcs, out.parent / (out.name + "_pdfs")), 3031
    else:
        out = Path("data/sr_pile_normal_v2")
        pdfs, seed = sorted(Path("data/sr_pile10k_pdfs").glob("*.pdf")), 2025
    if "--out" in sys.argv:
        out = Path(opt("--out", ""))
        assert not out.exists(), f"{out} exists"
    p = params(int(opt("--seed", seed)), float(opt("--spread", 0)))
    p.flip_prob, p.drop_blank = 0.5, False
    gt = shred(pdfs, out, p, 4, "none")
    print(f"{len(pdfs)} pages -> {len(gt.pieces)} pieces in {out}")


if __name__ == "__main__":
    main()
