"""Print kit for real sideways-fed shreds with hidden ground truth (model1_reassembly/docs/sideways_real_shreds.md).

    uv run python model1_reassembly/physical_tests/make_sideways_print.py [n_pages] [out.pdf]

Writes one duplex PDF: each sheet is a Serbian test page (front) and a position code (back).
The back is drawn for a long-edge flip, so a point at (x, y) on the front sits at
(W - x, y) on the back. Cuts of a sideways feed run left to right across the front,
so every strip covers a band of y and the whole width of the page:
  page id    8 vertical bars (bit present = thick bar) between two thin guard bars, crossing
             every strip, so each strip carries its page id
  position   two diagonal lines; where a strip crosses them gives its y (two lines so a
             torn or inkless spot on one still leaves the other)
The solver only ever sees front scans; the backs are for the evaluator.
Pages: a seeded sample of test set B's source pages (held-out test documents)."""
import json
import random
import sys
from pathlib import Path

import pymupdf

MM = 72 / 25.4
W, H = 210 * MM, 297 * MM
BITS_X0, BIT_PITCH = 30 * MM, 6 * MM
DIAG = [((80, 12), (195, 285)), ((195, 12), (80, 285))]   # mm on the back, as drawn


def back(page: pymupdf.Page, pid: int) -> None:
    def bar(x, w):
        page.draw_rect(pymupdf.Rect(x, 0, x + w, H), color=None, fill=(0, 0, 0))
    bar(BITS_X0 - 4 * MM, 0.6 * MM)                                # guard
    for b in range(8):
        if pid >> b & 1:
            bar(BITS_X0 + b * BIT_PITCH, 2.4 * MM)
        else:
            bar(BITS_X0 + b * BIT_PITCH + 1.0 * MM, 0.4 * MM)      # thin = 0, so every slot shows
    bar(BITS_X0 + 8 * BIT_PITCH, 0.6 * MM)                         # guard
    for (x0, y0), (x1, y1) in DIAG:
        page.draw_line(pymupdf.Point(x0 * MM, y0 * MM), pymupdf.Point(x1 * MM, y1 * MM), width=1.2 * MM)
    page.insert_text(pymupdf.Point(150 * MM, 8 * MM), f"evaluator only - sheet {pid:03d}", fontsize=7)


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("runs/physical/sideways_print.pdf")
    g = json.loads(Path("runs/deep/sr_testB_sideways/generator_params.json").read_text())
    srcs = [Path(p.replace("runs/deep/sr_testB_sideways_pdfs", "data/sr_pile10k_pdfs")) for p in g["pdfs"]]
    random.Random(2026).shuffle(srcs)
    doc, key = pymupdf.open(), []
    for pid, src in enumerate(srcs[:n], start=1):
        s = pymupdf.open(src)
        doc.insert_pdf(s, from_page=0, to_page=0)
        front = doc[-1]
        if abs(front.rect.width - W) > 3 or abs(front.rect.height - H) > 3:
            front.set_mediabox(pymupdf.Rect(0, 0, W, H))
        back(doc.new_page(width=W, height=H), pid)
        key.append({"sheet": pid, "source": str(src)})
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    out.with_suffix(".key.json").write_text(json.dumps(key, indent=1))
    print(f"{n} sheets -> {out} (key: {out.with_suffix('.key.json')})")


if __name__ == "__main__":
    main()
