"""Jev (TypeSafe, hosted) as the judge for word choices the local scorer is unsure of.

Local first (lm_fix.py): every doubtful word gets lexicon candidates scored by
image (CRNN CTC) + Serbian GPT-2 (gpt2-orao, lam 1). Words whose best two candidates
are within --margin nats are "ambiguous"; for each, Jev gets one Choice among the top
4 candidates. Each question carries its own line, with the word blanked, plus the
damaged spelling the scan read; the state holds what all questions share (what the
text is, the previous and next line). Code then decides:
  local   the local best
  jev     Jev's top choice on ambiguous words, the local best elsewhere
  both    product of the local softmax and Jev's probabilities
Pages are scored as in kill_test.py.

Sends only text lines from the simulated kill-test dev pages (public Serbian government
documents), never images; the user approved this test (30 Oct 2026, up to ~1,000
questions). Requests and answers are logged to runs/jev/stage2_requests.jsonl; the key
comes from TYPESAFE_API_KEY or .env and is never printed.

usage (from repo root):
  uv run --with rapidfuzz --with pymupdf --with transformers python model2_readable_page/word_correction/jev_fix.py --dry-run
  uv run --with rapidfuzz --with pymupdf --with transformers python model2_readable_page/word_correction/jev_fix.py
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import json
import pickle
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from eval_lines import score  # noqa: E402
from jev_probe import api_key, ask  # noqa: E402
from lexicon_fix import Lexicon, heldout  # noqa: E402
from lm_fix import LM, Reader, candidates  # noqa: E402
from train_lines import ROOT  # noqa: E402

WORD = re.compile(r"\w+")
LOG = ROOT / "runs/jev/stage2_requests.jsonl"

# ---- all question wording in one place ----
STATE_SOURCE = ("Lines of text read from a page of a Serbian government document (Cyrillic or Latin script). "
                "The page was shredded into narrow strips and pieced back together; letters at the cuts are "
                "damaged, so some words were misread.")


def choice_question(line_blanked: str, damaged: str, cands: list[str]) -> dict:
    return {"type": "choice",
            "instructions": (f"Which word belongs in the blank (____) in this line? «{line_blanked}» "
                             f"The damaged scan of that word reads «{damaged}»."),
            "criteria": {c: f"the word «{c}»" for c in cands}}


def local_pass(a, lex, reader, lm):
    """Local best for every doubtful word, keeping the candidate scores (cached)."""
    cache = ROOT / "runs/stage2/jev_fix_local.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    pages = json.loads((ROOT / a.lines).read_text())
    line_dir = ROOT / Path(a.lines).parent / "lines"
    out = []
    for r in pages:
        ls = sorted((l for l in r["lines"] if l["render"] == "lum" and l["finder"] == "proj"), key=lambda l: l["k"])
        page = {"page": r["page"], "lines": []}
        for l in ls:
            raw = l["crnn"]
            doubt = [m for m in WORD.finditer(raw) if len(m.group(0)) >= 4 and not any(c.isdigit() for c in m.group(0))
                     and m.group(0).lower() not in lex.words]
            cur, slots = raw, []
            if doubt:
                logp = reader.logp(line_dir / l["file"])
                for m in reversed(doubt):
                    w = m.group(0)
                    cands = [w] + [c for c in candidates(lex, w, 8) if c != w]
                    variants = [cur[:m.start()] + c + cur[m.end():] for c in cands]
                    s = reader.ctc_ll(logp, variants) + lm.loglik(variants)
                    order = np.argsort(-s)
                    cur = variants[order[0]]
                    slots.append({"start": m.start(), "damaged": w, "cands": [cands[i] for i in order],
                                  "scores": [float(s[i]) for i in order]})
            page["lines"].append({"raw": raw, "local": cur, "slots": slots[::-1]})   # left to right
        out.append(page)
        print(f"local {r['page']}", flush=True)
    cache.write_bytes(pickle.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", default="model2_readable_page/out_e2e_noleak/e2e_lines.json")
    ap.add_argument("--gt", default="runs/stage2/kill_dev/ground_truth.json")
    ap.add_argument("--model", default="runs/stage2/rec_noleak/model.pt")
    ap.add_argument("--margin", type=float, default=3.0, help="nats between the best two local candidates")
    ap.add_argument("--max_questions", type=int, default=1000)
    ap.add_argument("--jev", default="jev-latest")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train = [f for f in sorted((ROOT / "data/sr_gov_pdfs/train").glob("*.pdf")) if not heldout(f.name.rsplit("_p", 1)[0])]
    lex = Lexicon(train)
    pages = local_pass(a, lex, Reader(ROOT / a.model), LM("jerteh/gpt2-orao", dev))

    # one request per line with ambiguous words; one Choice per ambiguous word
    reqs = []
    for pi, p in enumerate(pages):
        for li, l in enumerate(p["lines"]):
            qs = {}
            for si, s in enumerate(l["slots"]):
                if len(s["cands"]) < 2 or s["scores"][0] - s["scores"][1] >= a.margin:
                    continue
                c0 = s["cands"][0]
                # the local line has this slot's chosen word at its position; blank it
                line_local = l["local"]
                pos = s["start"] + sum(len(t["cands"][0]) - len(t["damaged"]) for t in l["slots"][:si])
                blanked = line_local[:pos] + "____" + line_local[pos + len(c0):]
                qs[f"w{si}"] = choice_question(blanked, s["damaged"], s["cands"][:4])
            if qs:
                state = {"source": STATE_SOURCE,
                         "previous_line": p["lines"][li - 1]["local"] if li else "",
                         "next_line": p["lines"][li + 1]["local"] if li + 1 < len(p["lines"]) else ""}
                reqs.append((pi, li, state, qs))
    n_q = sum(len(r[3]) for r in reqs)
    print(f"{n_q} ambiguous words in {len(reqs)} lines (margin {a.margin} nats)")
    while n_q > a.max_questions:                                          # tighten until within budget
        a.margin *= 0.8
        reqs = [(pi, li, st, {k: q for k, q in qs.items()
                              if (lambda s: s["scores"][0] - s["scores"][1] < a.margin)(pages[pi]["lines"][li]["slots"][int(k[1:])])})
                for pi, li, st, qs in reqs]
        reqs = [r for r in reqs if r[3]]
        n_q = sum(len(r[3]) for r in reqs)
        print(f"  -> {n_q} questions at margin {a.margin:.2f}")
    if a.dry_run:
        print(json.dumps({"state": reqs[0][2], "questions": reqs[0][3]}, ensure_ascii=False, indent=1)[:1500])
        return

    key = api_key()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(LOG, "a") as log, ThreadPoolExecutor(8) as ex:
        resps = list(ex.map(lambda r: ask(key, a.jev, r[2], r[3], log), reqs))
    print(f"Jev: {len(reqs)} requests in {time.time() - t0:.0f}s, "
          f"{sum(x['usage']['input_tokens'] for x in resps):,} input tokens")

    jev_pick, both_pick = {}, {}
    for (pi, li, _, qs), resp in zip(reqs, resps):
        for qid, ans in resp["answers"].items():
            si = int(qid[1:])
            s = pages[pi]["lines"][li]["slots"][si]
            cands = s["cands"][:4]
            pj = np.array([ans["probabilities"].get(c, 0.0) for c in cands])
            sl = np.array(s["scores"][:4]); pl = np.exp(sl - sl.max()); pl /= pl.sum()
            jev_pick[(pi, li, si)] = cands[int(np.argmax(pj))]
            both_pick[(pi, li, si)] = cands[int(np.argmax(np.log(pl + 1e-9) + np.log(pj + 1e-9)))]

    gt = json.loads((ROOT / a.gt).read_text())["pages"]

    def rebuild(p, pi, picks):
        out = []
        for li, l in enumerate(p["lines"]):
            line, shift = l["raw"], 0
            for si, s in enumerate(l["slots"]):
                w = picks.get((pi, li, si), s["cands"][0])
                st = s["start"] + shift
                line = line[:st] + w + line[st + len(s["damaged"]):]
                shift += len(w) - len(s["damaged"])
            out.append(line)
        return "\n".join(out)

    res = {}
    for name, picks in (("local (image + gpt2-orao)", {}), ("Jev on ambiguous words", jev_pick),
                        ("local x Jev", both_pick)):
        sc = [score(rebuild(p, pi, picks), gt[p["page"]]["text"]) for pi, p in enumerate(pages)]
        w = np.array([x["word_recall"] for x in sc]); n = np.array([x["near_recall"] for x in sc])
        res[name] = {"median": float(np.median(w)), "mean": float(w.mean()), "near": float(np.median(n))}
        print(f"{name:28s} word recall median {np.median(w):.3f} (mean {w.mean():.3f}) | within 1 edit {np.median(n):.3f}")
    changed = sum(jev_pick[k] != pages[k[0]]["lines"][k[1]]["slots"][k[2]]["cands"][0] for k in jev_pick)
    print(f"Jev disagreed with the local choice on {changed} of {len(jev_pick)} ambiguous words")
    (ROOT / "runs/jev/stage2_results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
