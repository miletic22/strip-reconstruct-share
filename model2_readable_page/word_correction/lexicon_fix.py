"""Snap read words to real Serbian words (lexicon post-correction of the CRNN output).

Lexicon: the SrbAI word lists (Serbian-AI-Society/SrbAI, MIT; OpenOffice-derived,
264k full forms each in Cyrillic and Latin; data/external/srbai) plus every word of
the training PDFs, whose counts rank candidates (the held-out dev documents are left out).

Rule, per read word of 4+ letters with no digits that is not in the lexicon: take the
lexicon words within edit distance 1 (4-6 letters) or 2 (7+), of the same script; keep
the closest, ties broken by training-text frequency; keep the original case pattern.
Numbers are never changed (a wrong digit must stay visible, not be "corrected").

Scoring (main): the end-to-end CRNN lines of e2e.py (e2e_lines.json), pages scored as
in kill_test.py, before and after correction.

usage (from repo root):
  uv run --with rapidfuzz --with pymupdf python model2_readable_page/word_correction/lexicon_fix.py \
      --lines model2_readable_page/out_e2e_noleak/e2e_lines.json
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pymupdf
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from eval_lines import score  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DIC = ROOT / "data/external/srbai/repo/src/srbai/Resursi/Recnici"
SRBAI_REV = "717cae1f1cb57f2365d517ae6c10a554d0f3091d"   # SrbAI commit every reported number used
WORD = re.compile(r"\w+")


def heldout(doc: str) -> bool:
    return int(hashlib.sha1(doc.encode()).hexdigest(), 16) % 1000 / 1000 < 0.12


def is_cyr(w: str) -> bool:
    return any("Ѐ" <= c <= "ӿ" for c in w)


class Lexicon:
    def __init__(self, train_pdfs: list[Path]):
        head = subprocess.run(["git", "-C", str(DIC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head != SRBAI_REV:
            print(f"warning: SrbAI clone is at {head or '?'}, reported numbers used {SRBAI_REV[:7]}", file=sys.stderr)
        words = set()
        for name in ("Serbian (Cyrillic).dic", "Serbian (Latin).dic"):
            words |= {l.strip().lower() for l in open(DIC / name, encoding="utf-8") if l.strip()}
        self.freq = Counter()
        for f in train_pdfs:
            with pymupdf.open(f) as d:
                for p in d:
                    self.freq.update(w.lower() for w in WORD.findall(p.get_text()) if not any(c.isdigit() for c in w))
        words |= {w for w, c in self.freq.items() if c >= 2 and len(w) >= 2}
        self.words = words
        self.by = {}                                   # (script, length) -> list
        for w in words:
            self.by.setdefault((is_cyr(w), len(w)), []).append(w)

    def fix(self, w: str) -> str:
        lw = w.lower()
        if len(w) < 4 or any(c.isdigit() for c in w) or lw in self.words:
            return w
        maxd = 1 if len(w) <= 6 else 2
        cands = []
        for n in range(len(w) - maxd, len(w) + maxd + 1):
            pool = self.by.get((is_cyr(lw), n))
            if pool:
                cands += process.extract(lw, pool, scorer=Levenshtein.distance, score_cutoff=maxd, limit=20)
        if not cands:
            return w
        best = min(cands, key=lambda c: (c[1], -self.freq.get(c[0], 0)))[0]
        if w.isupper():
            return best.upper()
        if w[0].isupper():
            return best[0].upper() + best[1:]
        return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", default="model2_readable_page/out_e2e_noleak/e2e_lines.json")
    ap.add_argument("--gt", default="runs/stage2/kill_dev/ground_truth.json")
    ap.add_argument("--render", default="lum")
    ap.add_argument("--finder", default="proj")
    a = ap.parse_args()
    train = [f for f in sorted((ROOT / "data/sr_gov_pdfs/train").glob("*.pdf")) if not heldout(f.name.rsplit("_p", 1)[0])]
    lex = Lexicon(train)
    print(f"lexicon {len(lex.words)} words ({len(lex.freq)} distinct in {len(train)} training PDFs)", flush=True)
    gt = json.loads((ROOT / a.gt).read_text())["pages"]
    pages = json.loads((ROOT / a.lines).read_text())
    rows, changed, total = [], 0, 0
    for r in pages:
        ls = sorted((l for l in r["lines"] if l["render"] == a.render and l["finder"] == a.finder), key=lambda l: l["k"])
        before = "\n".join(l["crnn"] for l in ls)
        after_lines = []
        for l in ls:
            def sub(m):
                nonlocal changed, total
                total += 1
                f = lex.fix(m.group(0))
                changed += f != m.group(0)
                return f
            after_lines.append(WORD.sub(sub, l["crnn"]))
        after = "\n".join(after_lines)
        ref = gt[r["page"]]["text"]
        rows.append((score(before, ref), score(after, ref)))
    print(f"words changed: {changed} of {total}")
    for name, k in (("before", 0), ("after lexicon", 1)):
        w = np.array([x[k]["word_recall"] for x in rows]); n = np.array([x[k]["near_recall"] for x in rows])
        print(f"{name:15s} word recall median {np.median(w):.3f} (mean {w.mean():.3f}) | pages >= 0.90 "
              f"{(w >= 0.9).sum()}/{len(w)} | within 1 edit {np.median(n):.3f}")


if __name__ == "__main__":
    main()
