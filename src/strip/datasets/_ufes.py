"""Shared converter for the UFES mechanically strip-shredded datasets (Paixão et al.).

Source: datasets.zip from https://github.com/thiagopx/deeprec-pr20 (scripts/get_dataset.sh,
Google Drive id 1hWpdOemB4ERppMBYRgKItK5zoGgy_qc3). Unzipped layout:

    datasets/D1/mechanical/D###/strips/D###NN.jpg            S-MARQUES (60 pages, no masks)
    datasets/D2/mechanical/D###/strips/D###NN.jpeg + masks/   S-ISRI-OCR (20 pages)
    datasets/D3/mechanical/D###/strips/D###NN.jpg + masks/    S-CDIP (100 pages)
    datasets/D3/mechanical/annotation.json                    RVL-CDIP class + id per page

Ground truth, as read by the authors' loader (docrec/strips/strips.py, Strips._load_data):
strips are sorted by file name and NN (1-based) is the left-to-right position on the page.
One file is misnamed upstream (D1/D007/strips/D00709].jpg); we parse D<doc:3><pos:2> with a
regex, which gives the same order as their sorted() listing.

Shreds are VERTICAL strips. Each piece is rotated 90° clockwise, so the leftmost strip
becomes the top strip and the strip order runs top-to-bottom as in our contract (the page
text then reads top-to-bottom, rotated 90°).

Masks (D2, D3) are uint8 0/255 arrays of the strip image shape (the authors' semi-automatic
segmentation; the raw images are black outside the mask). Pixels outside the mask are
painted with the generator's backing colour (generate.BACKING_RGB, a matte blue card) and
every piece gets a PAD-pixel border of it, as the contract asks. A thin dark fringe from the
original black background can remain just inside the mask edge (JPEG bleed). D1 has no masks: its strips are
rectangular crops of the shredded paper on white, so the whole crop is kept.

Absent strips: in 48 S-MARQUES pages (D014-D061) numbering starts at NN = 02..05: the
leading (left-margin) strips are not in the release. They are recorded as None in
strip_ids and in `missing` with only their index, and the first present strip's top edge
is "unknown" rather than "page_edge". No pair is formed across them (nothing precedes).

Blank strips: the published protocol (PR 2020 §3.2, CVPR 2020) discards strips with no
dark pixels (docrec Strip.is_blank: mask-out filled white, gray, 5x5 Gaussian blur, no
pixel < 127). By default we drop them too and record them as missing pieces (None in
strip_ids), so the evaluator's true pairs match the papers' neighbour pairs; the cut
across a dropped blank is labelled "gap". Pass --keep-blanks to keep every strip.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from ..contract import CONTRACT_VERSION, GroundTruth, PageTruth, PieceTruth
from ..generate import BACKING_RGB

BACKING = np.array(BACKING_RGB[::-1], np.uint8)   # BGR of the generator's backing card
PAD = 30
INK_LEVEL = 160
NAME = re.compile(r"D(\d{3})(\d{2})\D*\.(jpe?g)$", re.IGNORECASE)

DATASETS = {
    "s_marques": {"subdir": "D1", "title": "S-MARQUES", "language": "pt_BR",
                  "shredder": "Cadence FRG712", "backing": "rectangular crops on white, padded with the blue backing"},
    "s_isri_ocr": {"subdir": "D2", "title": "S-ISRI-OCR", "language": "en_US",
                   "shredder": "Leadership 7348", "backing": "masked, painted blue"},
    "s_cdip": {"subdir": "D3", "title": "S-CDIP", "language": "en_US",
               "shredder": "Leadership 7348", "backing": "masked, painted blue"},
}


def is_blank(img: np.ndarray, mask: np.ndarray | None, thresh: int = 127) -> bool:
    """Same test as docrec Strip.is_blank."""
    filled = img.copy()
    if mask is not None:
        filled[mask == 0] = 255
    gray = cv2.cvtColor(filled, cv2.COLOR_BGR2GRAY)
    return not (cv2.GaussianBlur(gray, (5, 5), 0) < thresh).any()


def list_strips(doc_dir: Path) -> list[tuple[int, Path]]:
    found = []
    for f in (doc_dir / "strips").iterdir():
        m = NAME.match(f.name)
        if m:
            if m.group(1) != doc_dir.name[1:]:
                raise ValueError(f"{f} does not belong to {doc_dir.name}")
            found.append((int(m.group(2)), f))
    found.sort()
    pos = [p for p, _ in found]
    if not pos or pos != list(range(pos[0], pos[0] + len(pos))):
        raise ValueError(f"{doc_dir}: strip positions not contiguous: {pos}")
    return found


def to_piece(img: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Paint outside-mask pixels with the backing, pad with it, rotate 90° clockwise."""
    out = img.copy()
    if mask is not None:
        out[mask == 0] = BACKING
    out = cv2.copyMakeBorder(out, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=BACKING.tolist())
    return cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)


def convert(name: str, raw: Path, out: Path, keep_blanks: bool = False, seed: int = 0,
            jpeg_quality: int = 95) -> GroundTruth:
    cfg = DATASETS[name]
    root = raw / "datasets" / cfg["subdir"] / "mechanical"
    if not root.is_dir():
        raise SystemExit(f"{root} not found: unzip datasets.zip inside {raw} first")
    annotation = {}
    if (root / "annotation.json").exists():
        annotation = json.loads((root / "annotation.json").read_text())
    doc2image = {}
    if (root / "doc2image.json").exists():
        doc2image = json.loads((root / "doc2image.json").read_text())

    (out / "pieces").mkdir(parents=True, exist_ok=True)
    ids = random.Random(seed)
    pieces: dict[str, PieceTruth] = {}
    pages: dict[str, PageTruth] = {}
    missing: list[dict] = []
    meta_pages = {}

    for doc_dir in sorted(d for d in root.iterdir() if d.is_dir() and re.fullmatch(r"D\d{3}", d.name)):
        doc_id = doc_dir.name
        page_id = f"{doc_id}/p0"
        strips = list_strips(doc_dir)
        first = strips[0][0]          # some S-MARQUES pages start at NN > 01 upstream
        n = strips[-1][0]             # physical strips, absent leading ones included
        strip_ids: list[str | None] = [None] * (first - 1)
        for k in range(first - 1):
            missing.append({"page_id": page_id, "doc_id": doc_id, "strip_index": k,
                            "reason": "absent from the upstream release (leading strip)"})
        y = 0.0
        width = 0
        for pos, f in strips:
            k = pos - 1
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"cannot read {f}")
            mpath = doc_dir / "masks" / (f.name.rsplit(".", 1)[0] + ".npy")
            mask = np.load(mpath, allow_pickle=False) if mpath.exists() else None
            if mask is not None and mask.shape != img.shape[:2]:
                raise ValueError(f"mask shape {mask.shape} != image {img.shape} for {f}")
            h, w = img.shape[:2]     # h: along the cut; w: strip thickness
            width = max(width, h)
            inside = mask > 0 if mask is not None else np.ones((h, w), bool)
            ink = float((cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[inside] < INK_LEVEL).mean())
            pid = f"{ids.getrandbits(48):012x}"
            truth = PieceTruth(
                piece_id=pid, doc_id=doc_id, page_id=page_id, strip_index=k, n_strips=n,
                flipped=False, skew_deg=0.0, y_top=y, y_bottom=y + w,
                top_edge="page_edge" if k == 0 else "unknown",
                bottom_edge="page_edge" if k == n - 1 else "unknown",
                ink_fraction=ink)
            y += w
            if not keep_blanks and is_blank(img, mask):
                strip_ids.append(None)
                d = asdict(truth)
                d["reason"] = "blank strip, dropped as in the published protocol"
                d["source_file"] = f.relative_to(raw).as_posix()
                missing.append(d)
                continue
            piece = to_piece(img, mask)
            cv2.imwrite(str(out / "pieces" / f"{pid}.jpg"), piece, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            pieces[pid] = truth
            strip_ids.append(pid)
        pages[page_id] = PageTruth(page_id=page_id, doc_id=doc_id, text="", height_px=int(round(y)),
                                   width_px=int(width), strip_ids=strip_ids)
        info = {"n_strips": n, "n_absent_upstream": first - 1,
                "n_blank_dropped": sum(s is None for s in strip_ids) - (first - 1)}
        if doc_id in annotation:
            a = annotation[doc_id]
            if isinstance(a, str):   # stored as a Python-repr string upstream
                cat = re.search(r"'category':\s*'([^']*)'", a)
                rid = re.search(r"'id':\s*'([^']*)'", a)
                a = {"category": cat and cat.group(1), "id": rid and rid.group(1)}
            info["rvl_cdip"] = a
        if doc_id in doc2image:
            info["source_image"] = doc2image[doc_id]
        meta_pages[page_id] = info

    gt = GroundTruth(CONTRACT_VERSION, pieces, pages, missing)
    gt.save(out / "ground_truth.json")
    manifest = {
        "version": CONTRACT_VERSION,
        "scenario": {"mode": "individual", "dpi": 300, "flips_possible": False,
                     "pieces_may_be_missing": bool(missing),
                     "source": f"{cfg['title']} (mechanical strip shredder, real scans)"},
        "pieces": [{"id": pid, "file": f"pieces/{pid}.jpg"} for pid in sorted(pieces)],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    source = {
        "dataset": cfg["title"], "shredder": cfg["shredder"], "language": cfg["language"],
        "backing": cfg["backing"], "raw_subdir": f"datasets/{cfg['subdir']}/mechanical",
        "download": "https://github.com/thiagopx/deeprec-pr20 scripts/get_dataset.sh "
                    "(Google Drive id 1hWpdOemB4ERppMBYRgKItK5zoGgy_qc3)",
        "license": "none stated by the authors (no LICENSE in the repositories); research use, cite the papers",
        "conversion": {"rotation": "90 deg clockwise (left-to-right strip order -> top-to-bottom)",
                       "pad_px": PAD, "keep_blanks": keep_blanks, "seed": seed,
                       "edge_kinds": "page_edge at the physical page ends, unknown elsewhere",
                       "y_top_y_bottom": "cumulative strip thickness in source pixels (approximate)",
                       "skew_deg": "unknown, set to 0"},
        "pages": meta_pages,
    }
    (out / "source.json").write_text(json.dumps(source, indent=1))
    return gt


def main(name: str) -> None:
    cfg = DATASETS[name]
    ap = argparse.ArgumentParser(description=f"Convert {cfg['title']} into the strip contract")
    ap.add_argument("raw", type=Path, help="directory holding the unzipped datasets/ folder")
    ap.add_argument("out", type=Path)
    ap.add_argument("--keep-blanks", action="store_true",
                    help="keep blank strips (the published protocol drops them)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the random piece ids")
    args = ap.parse_args()
    gt = convert(name, args.raw, args.out, args.keep_blanks, args.seed)
    print(f"{cfg['title']}: {len(gt.pages)} pages, {len(gt.pieces)} pieces "
          f"({sum('source_file' in m for m in gt.missing)} blank strips dropped, "
          f"{sum('source_file' not in m for m in gt.missing)} absent upstream) -> {args.out}")
