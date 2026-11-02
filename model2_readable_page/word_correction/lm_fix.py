"""Noisy-channel word correction: the line image says which spellings fit the pixels,
a local Serbian language model says which fit the sentence.

For every doubtful word of a read line (4+ letters, no digits, not in the lexicon of
lexicon_fix.py) the candidates are the reading itself and the lexicon words within edit
distance 2 (3 for 9+ letters) of the same script, at most --k of them. Each candidate
line is scored as

    score = log p(line text | line image)  [the CRNN's CTC likelihood]
          + lam * log p(line text)          [local GPT-2, jerteh/gpt2-*, on the Latin
                                             transliteration: the models score Cyrillic badly]

and the best kept, word by word left to right. Numbers are never changed.
lam = 0 is image-only; the lexicon-only rule of lexicon_fix.py is also reported.

usage (from repo root):
  uv run --with rapidfuzz --with pymupdf --with transformers python model2_readable_page/word_correction/lm_fix.py \
      --lines model2_readable_page/out_e2e_noleak/e2e_lines.json --lm jerteh/gpt2-orao
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from eval_lines import score  # noqa: E402
from lexicon_fix import Lexicon, heldout, is_cyr  # noqa: E402
from train_lines import CRNN, H, ROOT  # noqa: E402
from strip.weights import torch_load  # noqa: E402
from strip.ocr import normalize_script  # noqa: E402

WORD = re.compile(r"\w+")
CYR2LAT = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ђ": "đ", "е": "e", "ж": "ž", "з": "z", "и": "i",
           "ј": "j", "к": "k", "л": "l", "љ": "lj", "м": "m", "н": "n", "њ": "nj", "о": "o", "п": "p", "р": "r",
           "с": "s", "т": "t", "ћ": "ć", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "č", "џ": "dž", "ш": "š"}
CYR2LAT.update({k.upper(): (v[0].upper() + v[1:]) for k, v in CYR2LAT.items()})


def to_lat(s: str) -> str:
    return "".join(CYR2LAT.get(c, c) for c in s)


ORAO = "jerteh/gpt2-orao"
ORAO_REV = "a7dfec6b4290bcb48e579e13e39d20d0ea574449"   # Hugging Face commit every reported number used


class LM:
    def __init__(self, name: str, dev, revision: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        revision = revision or (ORAO_REV if name == ORAO else None)
        self.tok = AutoTokenizer.from_pretrained(name, revision=revision)
        self.tok.pad_token_id = 0                 # eos sits outside these models' vocabulary: never feed it
        self.m = AutoModelForCausalLM.from_pretrained(name, revision=revision).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def loglik(self, texts: list[str]) -> np.ndarray:
        enc = self.tok([". " + to_lat(t) for t in texts], return_tensors="pt", padding=True).to(self.dev)
        logits = self.m(**enc).logits[:, :-1].float()
        tgt = enc.input_ids[:, 1:]
        lp = torch.log_softmax(logits, -1).gather(2, tgt[..., None])[..., 0]
        return (lp * enc.attention_mask[:, 1:]).sum(1).cpu().numpy()


class Reader:
    def __init__(self, model_path: Path):
        ck = torch_load(model_path)
        self.cs = ck["charset"]
        self.idx = {c: i + 1 for i, c in enumerate(self.cs)}
        self.m = CRNN(len(self.cs) + 1); self.m.load_state_dict(ck["model"]); self.m.eval()

    @torch.no_grad()
    def logp(self, path: Path) -> torch.Tensor:
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        im = cv2.resize(im, (max(8, round(im.shape[1] * H / im.shape[0])), H), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(1.0 - im.astype(np.float32) / 255.0)[None, None]
        return self.m(x).log_softmax(-1)[0]                                  # T, C

    def ctc_ll(self, logp: torch.Tensor, texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            y = [self.idx[c] for c in t if c in self.idx]
            if not y or len(y) > logp.shape[0]:
                out.append(-1e9); continue
            out.append(-F.ctc_loss(logp[:, None], torch.tensor([y]), torch.tensor([logp.shape[0]]),
                                   torch.tensor([len(y)]), reduction="sum", zero_infinity=True).item())
        return np.array(out)


def candidates(lex: Lexicon, w: str, k: int) -> list[str]:
    lw = w.lower()
    maxd = 2 if len(w) <= 8 else 3
    out = []
    for n in range(len(w) - maxd, len(w) + maxd + 1):
        pool = lex.by.get((is_cyr(lw), n))
        if pool:
            out += process.extract(lw, pool, scorer=Levenshtein.distance, score_cutoff=maxd, limit=k)
    out = sorted(out, key=lambda c: (c[1], -lex.freq.get(c[0], 0)))[:k]

    def case(c):
        return c.upper() if w.isupper() else (c[0].upper() + c[1:] if w[0].isupper() else c)
    return [case(c[0]) for c in out]


SHORT = set("иуоасккaiuosk") | {"je", "је", "da", "да", "se", "се", "na", "на", "za", "за", "od", "од", "do", "до",
                                    "po", "по", "sa", "са", "iz", "из", "ili", "или", "ne", "не"}


def span_candidates(lex: Lexicon, cur: str, m, k: int) -> list[tuple[int, int, str]]:
    """(start, end, replacement) options for a doubtful word at match m of `cur`: lexicon
    spellings (candidates), the word split in two (a space lost at a cut), and the word
    merged with the next one (a space invented at a cut)."""
    w = m.group(0)
    out = [(m.start(), m.end(), w)] + [(m.start(), m.end(), c) for c in candidates(lex, w, k) if c != w]
    lw = w.lower()
    for i in range(1, len(w)):                                      # split
        a_, b_ = lw[:i], lw[i:]
        if (a_ in lex.words or a_ in SHORT) and (b_ in lex.words or b_ in SHORT) and min(len(a_), len(b_)) >= 1 \
                and max(len(a_), len(b_)) >= 3:
            out.append((m.start(), m.end(), w[:i] + " " + w[i:]))
    nxt = WORD.search(cur, m.end())                                 # merge with the next word
    if nxt and cur[m.end():nxt.start()] == " " and not any(ch.isdigit() for ch in nxt.group(0)):
        joined = w + nxt.group(0)
        js = [joined] if joined.lower() in lex.words else []
        js += [c for c in candidates(lex, joined, 4) if Levenshtein.distance(c.lower(), joined.lower()) <= 1]
        out += [(m.start(), nxt.end(), j) for j in dict.fromkeys(js)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", default="model2_readable_page/out_e2e_noleak/e2e_lines.json")
    ap.add_argument("--gt", default="runs/stage2/kill_dev/ground_truth.json")
    ap.add_argument("--model", default="runs/stage2/rec_noleak/model.pt")
    ap.add_argument("--lm", default="jerteh/gpt2-orao")
    ap.add_argument("--lams", default="0,0.3,0.6,1.0")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--render", default="lum")
    ap.add_argument("--finder", default="proj")
    ap.add_argument("--out", default="model2_readable_page/out_e2e_noleak/lm_fix.json")
    ap.add_argument("--splitmerge", action="store_true", help="also try splitting and merging words at cuts")
    a = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train = [f for f in sorted((ROOT / "data/sr_gov_pdfs/train").glob("*.pdf")) if not heldout(f.name.rsplit("_p", 1)[0])]
    lex = Lexicon(train)
    reader, lm = Reader(ROOT / a.model), LM(a.lm, dev)
    lams = [float(x) for x in a.lams.split(",")]
    gt = json.loads((ROOT / a.gt).read_text())["pages"]
    pages = json.loads((ROOT / a.lines).read_text())
    line_dir = ROOT / Path(a.lines).parent / "lines"
    texts = {lam: {} for lam in lams}
    before, lexonly, t0, n_doubt = {}, {}, time.time(), 0
    for r in pages:
        ls = sorted((l for l in r["lines"] if l["render"] == a.render and l["finder"] == a.finder), key=lambda l: l["k"])
        out = {lam: [] for lam in lams}
        for l in ls:
            raw = l["crnn"]
            words = list(WORD.finditer(raw))
            doubt = [m for m in words if len(m.group(0)) >= 4 and not any(c.isdigit() for c in m.group(0))
                     and m.group(0).lower() not in lex.words]
            if not doubt:
                for lam in lams:
                    out[lam].append(raw)
                continue
            n_doubt += len(doubt)
            logp = reader.logp(line_dir / l["file"])
            for lam in lams:
                cur = raw
                for m in reversed(doubt):                                 # right to left keeps spans valid
                    w = m.group(0)
                    if a.splitmerge:
                        spans = span_candidates(lex, cur, m, a.k)
                        variants = list(dict.fromkeys(cur[:st] + c + cur[en:] for st, en, c in spans))
                    else:
                        cands = [w] + [c for c in candidates(lex, w, a.k) if c != w]
                        variants = [cur[:m.start()] + c + cur[m.end():] for c in cands]
                    s = reader.ctc_ll(logp, variants)
                    if lam:
                        s = s + lam * lm.loglik(variants)
                    cur = variants[int(np.argmax(s))]
                out[lam].append(cur)
        ref = gt[r["page"]]["text"]
        before[r["page"]] = score("\n".join(l["crnn"] for l in ls), ref)
        lexonly[r["page"]] = score("\n".join(WORD.sub(lambda m: lex.fix(m.group(0)), l["crnn"]) for l in ls), ref)
        for lam in lams:
            texts[lam][r["page"]] = score("\n".join(out[lam]), ref)
        print(f"{r['page']} done ({time.time() - t0:.0f}s, {n_doubt} doubtful words so far)", flush=True)

    def row(name, d):
        w = np.array([x["word_recall"] for x in d.values()]); n = np.array([x["near_recall"] for x in d.values()])
        print(f"{name:34s} word recall median {np.median(w):.3f} (mean {w.mean():.3f}) | >= 0.90 "
              f"{(w >= 0.9).sum()}/{len(w)} | within 1 edit {np.median(n):.3f}")
        return {"median": float(np.median(w)), "mean": float(w.mean()), "ge90": int((w >= 0.9).sum())}
    res = {"model alone": row("model alone", before), "lexicon nearest (lexicon_fix)": row("lexicon nearest", lexonly)}
    for lam in lams:
        name = f"image + {lam} x {a.lm.split('/')[-1]}" if lam else "image only (CTC over candidates)"
        res[name] = row(name, texts[lam])
    (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
