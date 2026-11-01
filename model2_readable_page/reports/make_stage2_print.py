"""Print pack for a real-shred Stage 2 development run (model2_readable_page/docs/stage2_physical_addendum.md).

Writes to --out:
  src/calibration.pdf   A4 calibration sheet (front): horizontal hairlines every 5 mm
                        (lengthwise shift and stretch of every strip), slanted lines of
                        slope 1 and 3 (paper lost at each cut shows as a jump of
                        slope x lost width), a 1 mm tick ruler, and Serbian Cyrillic /
                        Latin text and numbers in the common office fonts at 8-14 pt
                        (glyph shapes for font-aware filling, and a readability chart)
  src/<page>.pdf        dev pages: held-out (EdgeNet validation) documents only, never
                        the test split, at most 2 pages per document, text-dense first
  duplex.pdf, registry.json   from strip.datasets.physical_scans.make_backs: every
                        page gets the position code on its back (exact page and x of
                        every strip after shredding), as in physical_protocol_shredder.md
  pack.json             what is in the pack, with SHA-256 of every file

usage (from repo root):
  uv run python model2_readable_page/reports/make_stage2_print.py --out data/stage2_print --pages 16 --cal 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pymupdf

from strip.datasets.physical_scans import make_backs

ROOT = Path(__file__).resolve().parents[2]
MM = 72 / 25.4
FONTS = {"Times New Roman": "Times New Roman.ttf", "Arial": "Arial.ttf", "Calibri-like (Verdana)": "Verdana.ttf",
         "Georgia": "Georgia.ttf", "Courier New": "Courier New.ttf"}
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
CYR = "Љубазни фењерџија чађавог лица хоће да ми покаже штос."
LAT = "Ljubazni fenjerdžija čađavog lica hoće da mi pokaže štos."
NUM = "0123456789  1.083.333,33  404-2/87-2019-II  24.04.2019."


def heldout(doc: str) -> bool:
    return int(hashlib.sha1(doc.encode()).hexdigest(), 16) % 1000 / 1000 < 0.12


def calibration(path: Path, copy: int) -> None:
    doc = pymupdf.open()
    W, H = 210 * MM, 297 * MM
    pg = doc.new_page(width=W, height=H)
    sh = pg.new_shape()
    for y in range(15, 290, 5):                                    # hairlines across every cut
        sh.draw_line((8 * MM, y * MM), (202 * MM, y * MM))
    sh.finish(color=(0, 0, 0), width=0.25)
    for x0 in range(-180, 200, 20):                                # slope 1 and slope 3 lines, middle band
        sh.draw_line(((8 + x0) * MM, 120 * MM), ((8 + x0 + 60) * MM, 180 * MM))
    for x0 in range(0, 200, 10):
        sh.draw_line((x0 * MM, 185 * MM), ((x0 + 20 / 3) * MM, 205 * MM))
    sh.finish(color=(0, 0, 0), width=0.35)
    for x in range(8, 203):                                        # 1 mm ruler, 5 / 10 mm long ticks
        L = 4 if x % 10 == 0 else 2.5 if x % 5 == 0 else 1.5
        sh.draw_line((x * MM, 10 * MM), (x * MM, (10 + L) * MM))
    sh.finish(color=(0, 0, 0), width=0.2)
    sh.commit()
    pg.clip_to_rect(pymupdf.Rect(0, 0, W, H))
    # white boxes over the hairlines for the text block, then the text
    pg.draw_rect(pymupdf.Rect(8 * MM, 16 * MM, 202 * MM, 118 * MM), color=None, fill=(1, 1, 1))
    pg.draw_rect(pymupdf.Rect(8 * MM, 207 * MM, 202 * MM, 288 * MM), color=None, fill=(1, 1, 1))
    y = 22 * MM
    for name, f in list(FONTS.items())[:3]:
        pg.insert_font(fontname=name[:6].replace(" ", ""), fontfile=str(FONT_DIR / f))
        for size in (8, 10, 12, 14):
            pg.insert_text((10 * MM, y), f"{CYR}", fontname=name[:6].replace(" ", ""), fontsize=size)
            y += size * 1.35
            if size in (10, 14):
                pg.insert_text((10 * MM, y), f"{LAT}  {NUM}", fontname=name[:6].replace(" ", ""), fontsize=size)
                y += size * 1.35
        y += 4
    y = 213 * MM
    for name, f in list(FONTS.items())[3:]:
        pg.insert_font(fontname=name[:6].replace(" ", ""), fontfile=str(FONT_DIR / f))
        for size in (9, 11):
            pg.insert_text((10 * MM, y), CYR, fontname=name[:6].replace(" ", ""), fontsize=size)
            y += size * 1.35
            pg.insert_text((10 * MM, y), f"{LAT}  {NUM}", fontname=name[:6].replace(" ", ""), fontsize=size)
            y += size * 1.4
    pg.insert_font(fontname="arial", fontfile=str(FONT_DIR / "Arial.ttf"))
    pg.insert_text((10 * MM, 293 * MM), f"Stage 2 calibration sheet, copy {copy}. Print at 100% scale (no fit to page).",
                   fontname="arial", fontsize=7)
    doc.save(path)


def text_amount(pdf: Path) -> int:
    with pymupdf.open(pdf) as d:
        return sum(len(p.get_text().strip()) for p in d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/stage2_print")
    ap.add_argument("--pages", type=int, default=16)
    ap.add_argument("--cal", type=int, default=3, help="calibration sheet copies")
    a = ap.parse_args()
    out = ROOT / a.out
    src = out / "src"
    src.mkdir(parents=True, exist_ok=True)
    pdfs = []
    for k in range(1, a.cal + 1):
        p = src / f"calibration_{k}.pdf"
        calibration(p, k)
        pdfs.append(p)
    pool = [f for f in sorted((ROOT / "data/sr_gov_pdfs/train").glob("*.pdf")) if heldout(f.name.rsplit("_p", 1)[0])]
    pool.sort(key=text_amount, reverse=True)
    per_doc, picked = {}, []
    for f in pool:                                                 # text-dense first, <= 2 pages per document,
        d = f.name.rsplit("_p", 1)[0]                              # then spread over sources
        if per_doc.get(d, 0) < 2:
            per_doc[d] = per_doc.get(d, 0) + 1
            picked.append(f)
    by_src = {}
    for f in picked:
        by_src.setdefault(f.name.split("_")[0], []).append(f)
    chosen = []
    while len(chosen) < a.pages and any(by_src.values()):
        for s in sorted(by_src):
            if by_src[s] and len(chosen) < a.pages:
                chosen.append(by_src[s].pop(0))
    for f in chosen:
        with pymupdf.open(f) as d:
            if d.page_count == 1 and d[0].rect.width < d[0].rect.height:   # portrait single pages only
                (src / f.name).write_bytes(f.read_bytes())
                pdfs.append(src / f.name)
    reg = make_backs(pdfs, out)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "pack.json")
    pack = {"purpose": "Stage 2 real-shred development set (not the final test: test split untouched)",
            "calibration_copies": a.cal, "dev_pages": [p.name for p in pdfs[a.cal:]],
            "sha256": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (out / "pack.json").write_text(json.dumps(pack, indent=1, ensure_ascii=False))
    print(f"{len(pdfs)} sheets ({a.cal} calibration, {len(pdfs) - a.cal} dev pages) -> {out / 'duplex.pdf'}")


if __name__ == "__main__":
    main()
