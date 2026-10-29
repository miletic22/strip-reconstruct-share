"""RVL-CDIP slice -> single-page PDFs that strip-generate can cut.

    python -m strip.datasets.rvl_cdip <raw_dir> <pdf_dir> [--fetch] [--per-class 80]
    uv run strip-generate <pdf_dir> data/rvl_stack --flip-prob 0.1 --drop-frac 0.02 --seed 7

RVL-CDIP (Harley et al., ICDAR 2015) is 400k grayscale scans (~100 dpi, longest side
1000 px) from the Legacy Tobacco Document Library. The full set is ~38 GB, so we take a
slice of the *test* split from the Hugging Face parquet mirror chainyo/rvl-cdip:

  --fetch    pulls rows of the business classes below through the datasets-server rows
             API (rows are sorted by label, so we read one 100-row window per class and
             keep the rows whose label matches) and saves each image as
             <raw_dir>/rows/<class>_<row>.jpg plus rows.jsonl.
  parquet    any *.parquet shard already in <raw_dir> (e.g. test-00000-of-00015.parquet,
             labels 0-1 only) contributes up to --per-class pages of the classes it holds
             that are in CLASSES.

Each image becomes one US-Letter PDF page (image fitted, aspect kept), named
<class>_<row>.pdf, so the generator's doc_id is that stem and every doc has one page.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pymupdf
from PIL import Image

HF_DATASET = "chainyo/rvl-cdip"
LABELS = ["advertisement", "budget", "email", "file folder", "form", "handwritten", "invoice",
          "letter", "memo", "news article", "presentation", "questionnaire", "resume",
          "scientific publication", "scientific report", "specification"]
CLASSES = ["letter", "memo", "form", "invoice", "scientific report", "budget"]
FETCH_CLASSES = ["letter", "memo", "form", "invoice", "scientific report"]
ROWS_PER_CLASS = 2500       # RVL-CDIP test split: 40,000 rows, 16 balanced classes
API = "https://datasets-server.huggingface.co/rows"


def _get(url: str, tries: int = 6) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # 429 / transient
            if i == tries - 1:
                raise
            wait = 5 * 2 ** i
            print(f"  retry in {wait}s ({e})")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def fetch(raw: Path, per_class: int) -> None:
    out = raw / "rows"
    out.mkdir(parents=True, exist_ok=True)
    log = raw / "rows.jsonl"
    have = {json.loads(l)["file"] for l in log.read_text().splitlines()} if log.exists() else set()
    with log.open("a") as fh:
        for cls in FETCH_CLASSES:
            label = LABELS.index(cls)
            offset = label * ROWS_PER_CLASS + 400   # well inside the class block
            q = urllib.parse.urlencode({"dataset": HF_DATASET, "config": "default", "split": "test",
                                        "offset": offset, "length": 100})
            rows = json.loads(_get(f"{API}?{q}"))["rows"]
            rows = [r for r in rows if r["row"]["label"] == label][:per_class]
            print(f"{cls}: {len(rows)} rows from offset {offset}")
            for r in rows:
                name = f"{cls.replace(' ', '_')}_{r['row_idx']}.jpg"
                if name in have:
                    continue
                data = _get(r["row"]["image"]["src"])
                Image.open(io.BytesIO(data)).verify()
                (out / name).write_bytes(data)
                fh.write(json.dumps({"file": name, "split": "test", "row_idx": r["row_idx"],
                                     "label": label, "class": cls}) + "\n")
            time.sleep(2)


def images(raw: Path, per_class: int):
    """Yield (stem, PIL image) for the fetched rows, then for local parquet shards."""
    log = raw / "rows.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            yield Path(r["file"]).stem, Image.open(raw / "rows" / r["file"])
    shards = sorted(raw.glob("*.parquet"))
    if shards:
        import pyarrow.parquet as pq   # only needed for local shards
        for shard in shards:
            split = shard.name.split("-")[0]
            t = pq.read_table(shard)
            labels = t.column("label").to_pylist()
            counts: dict[int, int] = {}
            for i, lab in enumerate(labels):
                if LABELS[lab] not in CLASSES or LABELS[lab] in FETCH_CLASSES and log.exists():
                    continue
                if counts.get(lab, 0) >= per_class:
                    continue
                counts[lab] = counts.get(lab, 0) + 1
                img = t.column("image")[i].as_py()
                yield (f"{LABELS[lab].replace(' ', '_')}_{split}{shard.stem.split('-')[1]}_{i}",
                       Image.open(io.BytesIO(img["bytes"])))


def to_pdf(img: Image.Image, path: Path) -> None:
    img = img.convert("L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)          # US Letter, points
    page.insert_image(page.rect, stream=buf.getvalue(), keep_proportion=True)
    doc.save(path, deflate=True)
    doc.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="RVL-CDIP slice -> single-page PDFs")
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path, help="directory for the PDFs")
    ap.add_argument("--fetch", action="store_true", help="download rows via the HF datasets-server first")
    ap.add_argument("--per-class", type=int, default=80)
    args = ap.parse_args()
    if args.fetch:
        fetch(args.raw, args.per_class)
    args.out.mkdir(parents=True, exist_ok=True)
    n = 0
    for stem, img in images(args.raw, args.per_class):
        to_pdf(img, args.out / f"{stem}.pdf")
        n += 1
    print(f"{n} single-page PDFs -> {args.out}")


if __name__ == "__main__":
    main()
