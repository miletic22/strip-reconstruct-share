"""Page sources for self-supervised training, as 8-bit grayscale at 300 dpi.

Two kinds:
  * real pages: a PDF page rendered as it is (pymupdf), e.g. data/sr_gov_pdfs/train
  * re-laid-out pages: paragraphs taken from those PDFs' text layers, set again in
    new layouts (Times New Roman, Arial, Arial Narrow, Courier New; regular, bold,
    italic; 9-13 pt; justified or ragged; articles, lists, ruled tables,
    signature blocks, stamps) and in either Serbian script. Serbian Cyrillic and
    Latin transliterate one to one (Љ = Lj, Њ = Nj, Џ = Dž), so every paragraph
    can be printed in both without leaving the language.

PDFs are parsed with pymupdf only; nothing in them is executed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

DPI = 300
A4 = (2480, 3508)            # width, height at 300 dpi
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
FAMILIES = {
    "times": ("Times New Roman.ttf", "Times New Roman Bold.ttf", "Times New Roman Italic.ttf"),
    "arial": ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"),
    "narrow": ("Arial Narrow.ttf", "Arial Narrow Bold.ttf", "Arial Narrow Italic.ttf"),
    "courier": ("Courier New.ttf", "Courier New Bold.ttf", "Courier New Italic.ttf"),
}
FAMILY_P = {"times": 0.45, "arial": 0.3, "narrow": 0.1, "courier": 0.15}

# ---------------------------------------------------------------- transliteration

_C2L = dict(zip("АБВГДЂЕЖЗИЈКЛМНОПРСТЋУФХЦЧШабвгдђежзијклмнопрстћуфхцчш",
                ["A", "B", "V", "G", "D", "Đ", "E", "Ž", "Z", "I", "J", "K", "L", "M", "N", "O",
                 "P", "R", "S", "T", "Ć", "U", "F", "H", "C", "Č", "Š",
                 "a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "m", "n", "o",
                 "p", "r", "s", "t", "ć", "u", "f", "h", "c", "č", "š"]))
_C2L.update({"Љ": "Lj", "Њ": "Nj", "Џ": "Dž", "љ": "lj", "њ": "nj", "џ": "dž"})
_L2C_DI = {"DŽ": "Џ", "Dž": "Џ", "dž": "џ", "LJ": "Љ", "Lj": "Љ", "lj": "љ", "NJ": "Њ", "Nj": "Њ", "nj": "њ"}
_L2C = {v: k for k, v in _C2L.items() if len(v) == 1}
CYR = re.compile(r"[Ѐ-ӿ]")
LAT = re.compile(r"[A-Za-zČĆŽŠĐčćžšđ]")


def cyr2lat(s: str) -> str:
    out = []
    for i, ch in enumerate(s):
        t = _C2L.get(ch, ch)
        if len(t) == 2 and ch.isupper():
            nb = s[i + 1] if i + 1 < len(s) else ""
            pb = s[i - 1] if i else ""
            if nb.isupper() or (not nb.isalpha() and pb.isupper()):
                t = t.upper()                       # ЉУБАВ -> LJUBAV, Љубав -> Ljubav
        out.append(t)
    return "".join(out)


def lat2cyr(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        two = s[i:i + 2]
        if two in _L2C_DI:
            out.append(_L2C_DI[two])
            i += 2
            continue
        out.append(_L2C.get(s[i], s[i]))
        i += 1
    return "".join(out)


def script_of(text: str) -> str:
    c, latin = len(CYR.findall(text)), len(LAT.findall(text))
    return "cyr" if c >= latin else "lat"


def to_script(text: str, script: str) -> str:
    return cyr2lat(text) if script == "lat" else lat2cyr(cyr2lat(text))


# ---------------------------------------------------------------- real pages

def list_pages(pdf_dirs: list[Path]) -> list[tuple[Path, int]]:
    out = []
    for d in pdf_dirs:
        for pdf in sorted(Path(d).glob("*.pdf")):
            try:
                with pymupdf.open(pdf) as doc:
                    out += [(pdf, i) for i in range(len(doc))]
            except Exception:
                continue
    return out


def render_page(pdf: Path, pno: int, dpi: int = DPI, rgb: bool = True) -> np.ndarray:
    """(H, W, 3) uint8 RGB, or (H, W) gray with rgb=False."""
    with pymupdf.open(pdf) as doc:
        pix = doc[pno].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB if rgb else pymupdf.csGRAY, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n).squeeze().copy()


def paragraphs(pdf: Path) -> list[str]:
    """Text blocks of every page, lines joined, hyphenation at line ends undone."""
    out = []
    with pymupdf.open(pdf) as doc:
        for page in doc:
            for b in page.get_text("blocks"):
                if b[6] != 0:
                    continue
                t = re.sub(r"-\n(?=\w)", "", b[4])
                t = re.sub(r"\s+", " ", t).strip()
                if len(t) >= 3:
                    out.append(t)
    return out


# ---------------------------------------------------------------- re-layout

@dataclass
class _Style:
    family: str
    size_px: int
    leading: float
    left: int
    right: int
    top: int
    bottom: int
    justify: bool
    indent: int


def _font(family: str, kind: int, size_px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / FAMILIES[family][kind]), size_px)


def _wrap(words: list[str], font, width: int, indent: int = 0) -> list[list[str]]:
    lines, cur, cur_w = [], [], 0.0
    space = font.getlength(" ")
    for w in words:
        wl = font.getlength(w)
        avail = width - (indent if not lines else 0)
        if cur and cur_w + space + wl > avail:
            lines.append(cur)
            cur, cur_w = [w], wl
        else:
            cur_w += (space if cur else 0) + wl
            cur.append(w)
    if cur:
        lines.append(cur)
    return lines


class Layout:
    """Sets paragraphs on an A4 page until it is full."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        fam = rng.choice(list(FAMILY_P), p=list(FAMILY_P.values()))
        pt = rng.uniform(9, 13) if fam != "courier" else rng.uniform(9, 12)
        mm = DPI / 25.4
        self.s = _Style(str(fam), int(pt * DPI / 72), rng.uniform(1.05, 1.6),
                        int(rng.uniform(18, 35) * mm), int(rng.uniform(12, 25) * mm),
                        int(rng.uniform(12, 30) * mm), int(rng.uniform(12, 25) * mm),
                        bool(rng.random() < 0.6), int(rng.choice([0, 0, 1]) * rng.uniform(5, 15) * mm))
        self.img = Image.new("RGB", A4, (255, 255, 255))
        self.d = ImageDraw.Draw(self.img)
        self.y = self.s.top
        self.reg = _font(self.s.family, 0, self.s.size_px)
        self.bold = _font(self.s.family, 1, self.s.size_px)
        self.ital = _font(self.s.family, 2, self.s.size_px)
        g = int(rng.choice([0, 0, 0, 30, 60]))
        self.ink = (g, g, g)
        self.blue = tuple(int(v) for v in rng.choice([(20, 40, 170), (0, 0, 238), (40, 30, 120), (70, 40, 150)]))

    @property
    def width(self) -> int:
        return A4[0] - self.s.left - self.s.right

    @property
    def line_h(self) -> int:
        return int(self.s.size_px * self.s.leading)

    def full(self, need: int = 0) -> bool:
        return self.y + need > A4[1] - self.s.bottom

    def text_block(self, text: str, font=None, align: str | None = None, indent: int | None = None,
                   x0: int | None = None, width: int | None = None, fill=None, underline: bool = False) -> None:
        font = font or self.reg
        fill = fill or self.ink
        x0 = self.s.left if x0 is None else x0
        width = self.width if width is None else width
        indent = self.s.indent if indent is None else indent
        align = align or ("justify" if self.s.justify else "left")
        lines = _wrap(text.split(), font, width, indent)
        for k, ln in enumerate(lines):
            if self.full(self.line_h):
                return
            x = x0 + (indent if k == 0 else 0)
            avail = width - (indent if k == 0 else 0)
            lw = font.getlength(" ".join(ln))
            if align == "center":
                x = x0 + (width - lw) / 2
            elif align == "right":
                x = x0 + width - lw
            if align == "justify" and k < len(lines) - 1 and len(ln) > 1:
                gap = (avail - sum(font.getlength(w) for w in ln)) / (len(ln) - 1)
                x_start = x
                for w in ln:
                    self.d.text((x, self.y), w, font=font, fill=fill)
                    x += font.getlength(w) + gap
                lw = x - gap - x_start
                x = x_start
            else:
                self.d.text((x, self.y), " ".join(ln), font=font, fill=fill)
            if underline:
                uy = self.y + int(self.s.size_px * 1.05)
                self.d.rectangle([x, uy, x + lw, uy + max(2, self.s.size_px // 18)], fill=fill)
            self.y += self.line_h

    def gap(self, k: float = 0.6) -> None:
        self.y += int(self.line_h * k)

    def heading(self, text: str) -> None:
        self.gap(0.5)
        self.text_block(text[:120], font=self.bold, align="center", indent=0)
        self.gap(0.3)

    def rule(self) -> None:
        t = int(self.rng.integers(2, 6))
        self.d.rectangle([self.s.left, self.y, A4[0] - self.s.right, self.y + t], fill=self.ink)
        self.gap(0.8)

    def listing(self, items: list[str], script: str) -> None:
        for k, it in enumerate(items):
            mark = f"{k + 1})" if self.rng.random() < 0.5 else ("–" if self.rng.random() < 0.5 else "•")
            if self.full(self.line_h):
                return
            self.d.text((self.s.left + 40, self.y), mark, font=self.reg, fill=self.ink)
            self.text_block(it, x0=self.s.left + 130, width=self.width - 130, indent=0)

    def table(self, words: list[str]) -> None:
        cols = int(self.rng.integers(2, 6))
        rows = int(self.rng.integers(3, 10))
        cw = self.width / cols
        rh = int(self.line_h * self.rng.uniform(1.2, 2.2))
        if self.full(rh * 2):
            return
        f = self.reg if self.rng.random() < 0.7 else _font(self.s.family, 0, int(self.s.size_px * 0.85))
        lw = int(self.rng.integers(2, 5))
        y0, it = self.y, iter(words * 4)
        for r in range(rows):
            if self.full(rh):
                break
            for c in range(cols):
                cell = []
                for w in it:
                    if f.getlength(" ".join(cell + [w])) > cw - 30:
                        break
                    cell.append(w)
                    if self.rng.random() < 0.3:
                        break
                font = self.bold if r == 0 else f
                self.d.text((self.s.left + c * cw + 15, self.y + (rh - self.s.size_px) / 2),
                            " ".join(cell), font=font, fill=self.ink)
            self.y += rh
        for r in range(int((self.y - y0) / rh) + 1):
            yy = y0 + r * rh
            self.d.rectangle([self.s.left, yy, A4[0] - self.s.right, yy + lw - 1], fill=self.ink)
        for c in range(cols + 1):
            xx = self.s.left + int(c * cw) - (lw if c == cols else 0)
            self.d.rectangle([xx, y0, xx + lw - 1, self.y], fill=self.ink)
        self.gap(0.8)

    def signature(self, lines: list[str]) -> None:
        x0 = self.s.left + int(self.width * self.rng.uniform(0.45, 0.6))
        w = A4[0] - self.s.right - x0
        for ln in lines:
            self.text_block(ln, x0=x0, width=w, align="center", indent=0)
        if self.full(200):
            return
        # a hand-signature stroke and a stamp
        cx = x0 + w * self.rng.uniform(0.2, 0.8)
        t = np.linspace(0, 1, 200)
        xs = cx - 250 + 500 * t
        ys = self.y + 60 + 40 * np.sin(t * self.rng.uniform(10, 30)) * np.exp(-t) + 30 * t
        pts = list(zip(xs.tolist(), ys.tolist()))
        self.d.line(pts, fill=self.blue, width=int(self.rng.integers(3, 7)))
        if self.rng.random() < 0.6:
            r = int(self.rng.uniform(140, 220))
            sx = self.s.left + self.width * self.rng.uniform(0.15, 0.45)
            g = self.blue
            self.d.ellipse([sx - r, self.y - r // 2, sx + r, self.y + 1.5 * r], outline=g, width=5)
            self.d.ellipse([sx - r + 35, self.y - r // 2 + 35, sx + r - 35, self.y + 1.5 * r - 35],
                           outline=g, width=3)
        self.y += 220


def layout_page(paras: list[str], rng: np.random.Generator, script: str | None = None) -> np.ndarray:
    """Set a run of `paras` (one source document) on a new page; returns RGB uint8.
    Body text is black or dark gray; some paragraphs are blue underlined links, and
    signatures and stamps are blue, as on real Serbian official paper."""
    script = script or ("cyr" if rng.random() < 0.5 else "lat")
    lay = Layout(rng)
    paras = [to_script(p, script) for p in paras if p.strip()]
    if not paras:
        return np.asarray(lay.img)
    k = int(rng.integers(0, max(1, len(paras))))
    art = int(rng.integers(1, 60))
    word = {"cyr": "Члан", "lat": "Član"}[script]

    def nxt() -> str:
        nonlocal k
        k = (k + 1) % len(paras)
        return paras[k]

    # header: a few short centred or left lines
    if rng.random() < 0.7:
        align = "center" if rng.random() < 0.5 else "left"
        for _ in range(int(rng.integers(2, 6))):
            p = nxt()
            lay.text_block(p[:60], font=lay.bold if rng.random() < 0.5 else lay.reg, align=align, indent=0)
        lay.gap(1.0)
    while not lay.full(lay.line_h * 2):
        r = rng.random()
        if r < 0.55:
            link = rng.random() < 0.12
            lay.text_block(nxt(), fill=lay.blue if link else None, underline=link)
            lay.gap(rng.uniform(0, 0.8))
        elif r < 0.68:
            lay.heading(f"{word} {art}." if rng.random() < 0.6 else nxt()[:80])
            art += 1
        elif r < 0.78:
            lay.listing([nxt()[:300] for _ in range(int(rng.integers(2, 6)))], script)
        elif r < 0.86:
            lay.table(" ".join(nxt() for _ in range(3)).split())
        elif r < 0.9:
            lay.rule()
        elif r < 0.95:
            lay.text_block(nxt(), font=lay.ital if rng.random() < 0.5 else lay.bold)
        else:
            lay.signature([nxt()[:40] for _ in range(int(rng.integers(1, 3)))])
    return np.asarray(lay.img)
