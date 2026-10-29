"""Which local language model knows Serbian government prose best, for our two uses?

Text comes from the text layers of data/sr_gov_pdfs/train (real documents).
  shredder test   a real line is cut into chunks of strip width (~4 mm at 11 pt ≈
                  2-3 characters); two neighbouring chunks are swapped. Accuracy =
                  how often the model gives the original line higher probability.
                  This is what text-level search will ask the model.
  next-line test  for a line, rank its true successor among 20 candidates (19 random
                  lines from other documents) by PMI. Top-1 accuracy.
Also reports pairs scored per second on this machine.

usage: lm_bakeoff.py <model> [<model> ...] [--pdfs data/sr_gov_pdfs/train] [--n 400]
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pymupdf

from strip.lm import DiscriminatorScorer, LineScorer
from strip.serbian import is_cyrillic


def page_lines(pdf: Path) -> list[str]:
    with pymupdf.open(pdf) as doc:
        out = []
        for block in doc[0].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = " ".join(s["text"] for s in line["spans"]).strip()
                if sum(c.isalpha() for c in text) >= 20:
                    out.append(" ".join(text.split()))
        return out


def swap_chunks(line: str, rng: random.Random, width: int = 3) -> str | None:
    chunks = [line[i:i + width] for i in range(0, len(line), width)]
    if len(chunks) < 6:
        return None
    k = rng.randrange(1, len(chunks) - 2)
    if chunks[k] == chunks[k + 1]:
        return None
    chunks[k], chunks[k + 1] = chunks[k + 1], chunks[k]
    return "".join(chunks)


CYR = "АБВГДЂЕЖЗИЈКЛЉМНЊОПРСТЋУФХЦЧЏШабвгдђежзијклљмнњопрстћуфхцчџш"
LAT = ["A", "B", "V", "G", "D", "Đ", "E", "Ž", "Z", "I", "J", "K", "L", "Lj", "M", "N", "Nj", "O", "P",
       "R", "S", "T", "Ć", "U", "F", "H", "C", "Č", "Dž", "Š",
       "a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "lj", "m", "n", "nj", "o", "p",
       "r", "s", "t", "ć", "u", "f", "h", "c", "č", "dž", "š"]
TO_LATIN = {ord(c): l for c, l in zip(CYR, LAT)}


def foreign_chunk(line: str, other: str, rng: random.Random, width: int = 3) -> str | None:
    """Replace one strip-width chunk with the chunk at the same offset of another
    line: what a wrong neighbouring strip contributes to every line it crosses."""
    n = min(len(line), len(other)) // width
    if n < 4:
        return None
    k = rng.randrange(1, n - 1) * width
    if line[k:k + width] == other[k:k + width]:
        return None
    return line[:k] + other[k:k + width] + line[k + width:]


def build_tests(pdfs: Path, n: int, latin: bool = False, seed: int = 0):
    """(swaps, foreign, nexts) test items from real Serbian lines; deterministic for a seed."""
    rng = random.Random(seed)
    docs = {p.stem.rsplit("_p", 1)[0]: [] for p in sorted(pdfs.glob("*.pdf"))}
    for p in sorted(pdfs.glob("*.pdf")):
        docs[p.stem.rsplit("_p", 1)[0]] += page_lines(p)
    all_lines = [(d, l) for d, ls in docs.items() for l in ls]
    cyr = lambda s: sum("Ѐ" <= c <= "ӿ" for c in s) > sum(c.isascii() and c.isalpha() for c in s)

    swaps = []
    for d, l in rng.sample(all_lines, min(len(all_lines), n * 2)):
        s = swap_chunks(l, rng)
        if s:
            swaps.append((l, s))
        if len(swaps) >= n:
            break
    foreign = []
    for d, l in rng.sample(all_lines, min(len(all_lines), n * 2)):
        od, o = rng.choice(all_lines)
        if od == d or cyr(o) != cyr(l):
            continue
        f = foreign_chunk(l, o, rng)
        if f:
            foreign.append((l, f))
        if len(foreign) >= n:
            break
    if latin:
        swaps = [(a.translate(TO_LATIN), b.translate(TO_LATIN)) for a, b in swaps]
        foreign = [(a.translate(TO_LATIN), b.translate(TO_LATIN)) for a, b in foreign]
    nexts = []
    for d, ls in docs.items():
        for a, b in zip(ls, ls[1:]):
            others = [l for dd, l in rng.sample(all_lines, 60) if dd != d][:19]
            nexts.append((a, b, others))
    rng.shuffle(nexts)
    nexts = nexts[: n // 4]
    if latin:
        nexts = [(a.translate(TO_LATIN), b.translate(TO_LATIN), [o.translate(TO_LATIN) for o in os])
                 for a, b, os in nexts]
    print(f"{len(all_lines)} lines from {len(docs)} documents; {len(swaps)} swap tests "
          f"({sum(cyr(l) for l, _ in swaps)} Cyrillic), {len(nexts)} next-line tests\n")

    return swaps, foreign, nexts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--pdfs", type=Path, default=Path("data/sr_gov_pdfs/train"))
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--latin", action="store_true", help="transliterate everything to Latin first")
    args = ap.parse_args()

    swaps, foreign, nexts = build_tests(args.pdfs, args.n, args.latin)

    for name in args.models:
        t = time.time()
        disc = "bertic" in name
        sc = DiscriminatorScorer(name) if disc else LineScorer(name, latin=False)  # the script controls it
        load = time.time() - t
        t = time.time()
        f_orig = sc.fluency([l for l, _ in swaps], max_chars=400)
        f_swap = sc.fluency([s for _, s in swaps], max_chars=400)
        swap_s = time.time() - t
        ok = f_orig > f_swap
        is_c = np.array([is_cyrillic(l) for l, _ in swaps]) if not args.latin else np.array([True] * len(swaps))
        g_orig = sc.fluency([l for l, _ in foreign], max_chars=400)
        g_for = sc.fluency([f for _, f in foreign], max_chars=400)
        fok = g_orig > g_for
        t = time.time()
        top1 = []
        for a, b, others in ([] if disc else nexts):
            cands = [b] + others
            pmi = sc.pmi([(a, c) for c in cands])[:, 0]
            top1.append(int(np.argmax(pmi)) == 0)
        next_s = time.time() - t
        n_pairs = 2 * len(swaps) + 2 * len(foreign) + (0 if disc else 20 * len(nexts))
        print(f"{name + (' [latin]' if args.latin else ''):<42} swap {ok.mean():.3f} (Cyr {ok[is_c].mean():.3f}, Lat {ok[~is_c].mean() if (~is_c).any() else float('nan'):.3f})  "
              f"foreign {fok.mean():.3f}  "
              f"next-line top-1 {np.mean(top1) if top1 else float('nan'):.3f}  {n_pairs / (swap_s + next_s):.0f} seq/s  load {load:.0f}s",
              flush=True)
        del sc


if __name__ == "__main__":
    main()
