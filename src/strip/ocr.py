"""OCR each piece in both orientations with Tesseract.

The OCR input is the piece's ink map (backing and paper tint removed), so the
same image works for scans on any backing. Per orientation we keep:
  - readability: sum over recognised words of confidence × length, alphabetic
    words only. The readable orientation scores far higher, which makes this
    a stronger orientation signal than glyph shape on short strips.
  - complete text lines: lines not touching a cut edge, top to bottom.
"""

from __future__ import annotations

import csv
import io
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from .pieces import Piece, rotated

# Serbian in both scripts, with English for loanwords and codes. Project-local
# traineddata (models/tessdata) is used when present; see README.
LANGS = os.environ.get("STRIP_OCR_LANGS", "srp+srp_latn+eng")
_LOCAL = os.path.join(os.path.dirname(__file__), "..", "..", "models", "tessdata")
TESSDATA = os.environ.get("TESSDATA_PREFIX") or (os.path.abspath(_LOCAL) if os.path.isdir(_LOCAL) else None)


@dataclass
class PieceText:
    readability: float = 0.0
    lines: list[str] = field(default_factory=list)   # complete lines, top to bottom
    text: str = ""                                    # every recognised word, reading order


# Letters that look identical in Cyrillic and Latin. Tesseract run with both
# Serbian scripts mixes them inside a word; each line is mapped to its dominant
# script. (Visual look-alikes, not transliteration: Cyrillic р is Latin p here.)
_CYR_LOOK = "аеојсрхуАВЕКМНОРСТХЈ"
_LAT_LOOK = "aeojcpxyABEKMHOPCTXJ"
_TO_LAT = str.maketrans(_CYR_LOOK, _LAT_LOOK)
_TO_CYR = str.maketrans(_LAT_LOOK, _CYR_LOOK)


def normalize_script(line: str) -> str:
    cyr = sum("\u0400" <= c <= "\u04ff" for c in line)
    lat = sum(c.isalpha() and c.isascii() or c in "čćšžđČĆŠŽĐ" for c in line)
    return line.translate(_TO_CYR if cyr > lat else _TO_LAT)


def _tesseract(gray: np.ndarray) -> list[dict]:
    ok, png = cv2.imencode(".png", gray)
    env = dict(os.environ, OMP_THREAD_LIMIT="1", **({"TESSDATA_PREFIX": TESSDATA} if TESSDATA else {}))
    out = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "6", "-l", LANGS, "-c", "tessedit_create_tsv=1"],
                         input=png.tobytes(), capture_output=True, check=False, env=env)
    rows = list(csv.DictReader(io.StringIO(out.stdout.decode("utf-8", "replace")), delimiter="\t",
                               quoting=csv.QUOTE_NONE))
    return [r for r in rows if r.get("level") == "5" and r.get("text", "").strip()]


def read_view(v: Piece) -> PieceText:
    gray = (255 - 255 * v.ink).astype(np.uint8)
    pad = 20
    gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    words = _tesseract(gray)
    top, bot = float(np.median(v.top)) + pad, float(np.median(v.bottom)) + pad

    readability = 0.0
    lines: dict[tuple, list] = {}
    for w in words:
        text, conf = w["text"].strip(), float(w["conf"])
        alpha = sum(c.isalpha() for c in text)
        if conf > 0 and alpha >= 2 and alpha >= 0.6 * len(text):
            readability += conf / 100 * alpha
        y0 = int(w["top"])
        y1 = y0 + int(w["height"])
        key = (w["block_num"], w["par_num"], w["line_num"])
        lines.setdefault(key, []).append((int(w["left"]), y0, y1, text, conf))

    complete = []
    for ws in lines.values():
        y0, y1 = min(w[1] for w in ws), max(w[2] for w in ws)
        if y0 <= top + 3 or y1 >= bot - 3:
            continue                       # cut through: letters are fragments
        ws.sort()
        complete.append((y0, normalize_script(" ".join(w[3] for w in ws))))
    complete.sort()
    ordered = sorted(lines.values(), key=lambda ws: min(w[1] for w in ws))
    text = "\n".join(normalize_script(" ".join(w[3] for w in sorted(ws))) for ws in ordered)
    return PieceText(readability, [t for _, t in complete], text)


def _read_both(p: Piece) -> tuple[PieceText, PieceText]:
    return read_view(p), read_view(rotated(p))


def read_pieces(pieces: list[Piece], workers: int = 8) -> list[tuple[PieceText, PieceText]]:
    """(as scanned, turned 180°) text for every piece."""
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_read_both, pieces, chunksize=4))
