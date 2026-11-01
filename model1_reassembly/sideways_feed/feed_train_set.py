"""Normal-feed twin of train2, for training the feed detector (strip.feed).

    uv run python model1_reassembly/sideways_feed/feed_train_set.py

The 240 train2 pages (training-side documents) turned back upright and shredded the normal
way with the same edge-calibrated settings (sideways_sets_v2.params), seed 4040, into
runs/deep/sr_train_normal_v2. With train2 itself this gives the detector 240 pages of each
feed from the training side; the dev and test sets stay untouched."""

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
    out = Path("runs/deep/sr_train_normal_v2")
    pdf_dir = out.parent / (out.name + "_pdfs")
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdfs = []
    for src in sorted(Path("runs/deep/sr_train_sideways_v2_pdfs").glob("*.pdf")):
        d = pymupdf.open(src)
        for page in d:
            page.set_rotation((page.rotation - 90) % 360)
        d.save(pdf_dir / src.name)
        pdfs.append(pdf_dir / src.name)
    gt = shred(pdfs, out, params(4040), 8, "none")
    print(f"{len(pdfs)} pages -> {len(gt.pieces)} pieces in {out}")


if __name__ == "__main__":
    main()
