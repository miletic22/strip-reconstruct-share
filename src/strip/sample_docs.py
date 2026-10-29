"""Practice PDFs for when no real corpus is at hand.

Produces memos, letters, reports and invoices. Invoices share one template on
purpose: near-duplicate layouts are one of the hard cases for reconstruction.
The prose is templated, so it is weaker language-model evidence than real text;
use real corpora (RVL-CDIP, arXiv, your own PDFs) for any reported number.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pymupdf

NAMES = ["A. Okafor", "M. Lindqvist", "R. Patel", "J. Moreau", "S. Tanaka", "L. Brennan",
         "D. Novak", "C. Alvarez", "H. Kowalski", "E. Mensah", "T. Fischer", "N. Haddad"]
COMPANIES = ["Northgate Holdings", "Bellweather Capital", "Ironbridge Partners",
             "Calder & Finch LLP", "Meridian Logistics", "Harbor Point Realty"]
TOPICS = ["the lease renewal at 41 Water Street", "the third-quarter budget revision",
          "the vendor consolidation plan", "the zoning variance application",
          "the refinancing of the Elm Avenue property", "the audit of regional expenses",
          "the tenant improvement allowance", "the acquisition timeline"]
SUBJECTS = ["The committee", "Our counsel", "The lender", "The finance team", "The tenant",
            "The board", "The appraiser", "Management"]
VERBS = ["has requested", "will review", "has not yet approved", "expects to finalize",
         "raised concerns about", "recommended changes to", "signed off on", "postponed"]
OBJECTS = ["the revised term sheet", "the draft agreement", "the cost estimates",
           "the inspection report", "the payment schedule", "the environmental survey",
           "the closing documents", "the updated rent roll"]
TAILS = ["before the end of the month", "pending further information", "by Friday",
         "subject to the conditions discussed", "after the site visit",
         "once the title search is complete", "in the next meeting", "without delay"]
CONNECT = ["In addition,", "However,", "As a result,", "Separately,", "For that reason,",
           "In the meantime,", "Accordingly,", "To be clear,"]


def sentence(rng: random.Random, lead: bool = False) -> str:
    s = f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(OBJECTS)} {rng.choice(TAILS)}."
    if not lead and rng.random() < 0.4:
        s = f"{rng.choice(CONNECT)} {s[0].lower()}{s[1:]}"
    return s


def paragraph(rng: random.Random, n: tuple[int, int] = (3, 6)) -> str:
    return " ".join(sentence(rng, i == 0) for i in range(rng.randint(*n)))


def _write(page: pymupdf.Page, rect: pymupdf.Rect, text: str, font: str, size: float) -> float:
    """Insert text, shrinking the box until it fits. Returns the y below the text."""
    while size > 6:
        spare = page.insert_textbox(rect, text, fontname=font, fontsize=size)
        if spare >= 0:
            return rect.y1 - spare
        size -= 0.5
    return rect.y1


def memo(rng: random.Random, doc: pymupdf.Document) -> None:
    page = doc.new_page()
    font = rng.choice(["helv", "tiro"])
    page.insert_text((72, 80), "MEMORANDUM", fontname="hebo", fontsize=18)
    hdr = (f"TO: {rng.choice(NAMES)}\nFROM: {rng.choice(NAMES)}\n"
           f"DATE: {rng.randint(1, 28)} March 2026\nRE: {rng.choice(TOPICS).capitalize()}")
    y = _write(page, pymupdf.Rect(72, 100, 540, 180), hdr, font, 11)
    page.draw_line((72, y + 6), (540, y + 6))
    body = "\n\n".join(paragraph(rng) for _ in range(rng.randint(3, 5)))
    _write(page, pymupdf.Rect(72, y + 20, 540, 740), body, font, 11)


def letter(rng: random.Random, doc: pymupdf.Document) -> None:
    for p in range(rng.randint(1, 2)):
        page = doc.new_page()
        font = "tiro"
        y = 72
        if p == 0:
            co = rng.choice(COMPANIES)
            page.insert_text((72, 72), co, fontname="tibo", fontsize=16)
            page.insert_text((72, 88), f"{rng.randint(10, 999)} Market Street, Suite {rng.randint(100, 900)}",
                             fontname=font, fontsize=9)
            y = _write(page, pymupdf.Rect(72, 120, 540, 200),
                       f"Dear {rng.choice(NAMES)},\n\nRe: {rng.choice(TOPICS)}", font, 11)
        body = "\n\n".join(paragraph(rng, (4, 7)) for _ in range(rng.randint(3, 5)))
        _write(page, pymupdf.Rect(72, y + 16, 540, 720), body, font, 11)
        page.insert_text((300, 770), f"- {p + 1} -", fontname=font, fontsize=9)


def report(rng: random.Random, doc: pymupdf.Document) -> None:
    for p in range(rng.randint(1, 3)):
        page = doc.new_page()
        y = 72.0
        for s in range(rng.randint(2, 3)):
            title = f"{p + 1}.{s + 1} {rng.choice(TOPICS).capitalize()}"
            page.insert_text((72, y + 14), title, fontname="hebo", fontsize=13)
            y = _write(page, pymupdf.Rect(72, y + 24, 540, min(y + 260, 740)),
                       paragraph(rng, (5, 9)), "helv", 10) + 18
            if y > 700:
                break


def invoice(rng: random.Random, doc: pymupdf.Document) -> None:
    """Same template every time: only the field values change."""
    page = doc.new_page()
    page.insert_text((72, 80), "Meridian Logistics", fontname="hebo", fontsize=16)
    page.insert_text((400, 80), "INVOICE", fontname="hebo", fontsize=20)
    page.insert_text((400, 100), f"No. {rng.randint(10000, 99999)}", fontname="cour", fontsize=10)
    page.insert_text((72, 130), f"Bill to: {rng.choice(COMPANIES)}", fontname="helv", fontsize=10)
    page.draw_rect(pymupdf.Rect(72, 160, 540, 180), fill=(0.85, 0.85, 0.85))
    for x, h in [(76, "Item"), (330, "Qty"), (400, "Unit"), (470, "Amount")]:
        page.insert_text((x, 174), h, fontname="hebo", fontsize=10)
    y, total = 196, 0.0
    for _ in range(rng.randint(4, 14)):
        qty, unit = rng.randint(1, 40), rng.randint(5, 900) + rng.choice([0, 0.5, 0.99])
        total += qty * unit
        item = f"{rng.choice(['Freight', 'Storage', 'Handling', 'Insurance', 'Customs'])} - {rng.choice(OBJECTS)}"
        for x, v in [(76, item), (330, str(qty)), (400, f"{unit:,.2f}"), (470, f"{qty * unit:,.2f}")]:
            page.insert_text((x, y), v, fontname="cour", fontsize=9)
        page.draw_line((72, y + 5), (540, y + 5), color=(0.8, 0.8, 0.8))
        y += 20
    page.insert_text((400, y + 20), f"Total: {total:,.2f}", fontname="hebo", fontsize=11)
    page.insert_text((72, 760), "Payment due within 30 days.", fontname="helv", fontsize=8)


KINDS = {"memo": memo, "letter": letter, "report": report, "invoice": invoice}


def make_docs(out: Path, n: int, seed: int = 0) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    paths = []
    for i in range(n):
        kind = rng.choice(list(KINDS))
        doc = pymupdf.open()
        KINDS[kind](rng, doc)
        path = out / f"{i:04d}_{kind}.pdf"
        doc.save(path)
        paths.append(path)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    paths = make_docs(args.out, args.n, args.seed)
    print(f"wrote {len(paths)} PDFs to {args.out}")


if __name__ == "__main__":
    main()
