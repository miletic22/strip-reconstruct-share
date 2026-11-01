"""Is TypeSafe's Jev (hosted) useful as a Serbian text judge? Compare it with the
local default (JeRTeh Vrabac) on identical items.

Sends only lines of text from public government PDFs in the TRAINING split
(data/sr_gov_pdfs/train, gathered from open portals); never test pages, never
images, never case material. The key is read from TYPESAFE_API_KEY or the
project's .env and is never printed.

Tests (frozen to runs/jev/tests.json on first run, reused afterwards):
  swap / foreign   two Nouls in one request ("does this line read as intact Serbian?"),
                   one per version; code picks the higher probability
  next             20 Nouls sharing `previous_line` as state, one per candidate; code takes
                   the most probable

usage: jev_probe.py [--n 100] [--model jev-latest] [--dry-run]
"""

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]
import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from lm_bakeoff import build_tests  # noqa: E402

from strip.lm import LineScorer  # noqa: E402

API = "https://api.typesafe.ai/v1/systemone"
OUT = Path("runs/jev")

# ---- all question wording lives here (TypeSafe skill: one place to audit) ----
LINE_STATE = {"source": "One line of text read from a scanned Serbian government document "
                        "(Cyrillic or Latin script). The page was shredded into narrow vertical "
                        "strips and pieced back together, so a wrong strip would put a few "
                        "characters from elsewhere into the line."}


def intact_question(line: str) -> dict:
    return {"type": "noul",
            "instructions": f"Does this line read as intact Serbian text, with every word whole and in place? «{line}»",
            "criteria": {"true": "Every word is a real, correctly spelled Serbian word in a sensible order.",
                         "false": "Some characters inside a word are swapped or come from a different word, "
                                  "so at least one word is garbled."}}


def follows_question(candidate: str) -> dict:
    return {"type": "noul",
            "instructions": f"Is this the line that comes directly after `previous_line` in the same document? «{candidate}»",
            "criteria": {"true": "It continues the same sentence, list or heading that `previous_line` is part of.",
                         "false": "It belongs to a different document or a different place in the text."}}


def api_key() -> str:
    key = os.environ.get("TYPESAFE_API_KEY")
    env = Path(".env")
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("TYPESAFE_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        sys.exit("TYPESAFE_API_KEY not set: add `TYPESAFE_API_KEY=...` to .env in the project root")
    return key


def ask(key: str, model: str, state, questions: dict, log) -> dict:
    body = json.dumps({"model": model, "state": state, "questions": questions}).encode()
    req = urllib.request.Request(API, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                resp = json.loads(r.read())
                log.write(json.dumps({"state": state, "questions": questions, "response": resp},
                                     ensure_ascii=False) + "\n")
                return resp
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"TypeSafe API error {e.code}: {e.read()[:300]!r}") from None
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--model", default="jev-latest")
    ap.add_argument("--dry-run", action="store_true", help="build and count requests, send nothing")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tests_path = OUT / "tests.json"
    if tests_path.exists():
        t = json.loads(tests_path.read_text())
        swaps, foreign, nexts = t["swaps"], t["foreign"], t["nexts"]
    else:
        swaps, foreign, nexts = build_tests(Path("data/sr_gov_pdfs/train"), args.n * 4, seed=1)
        swaps, foreign, nexts = swaps[:args.n], foreign[:args.n], nexts[:args.n]
        tests_path.write_text(json.dumps({"swaps": swaps, "foreign": foreign, "nexts": nexts}, ensure_ascii=False))
    n_req = len(swaps) + len(foreign) + len(nexts)
    chars = sum(len(a) + len(b) for a, b in swaps + foreign) + sum(len(a) + len(b) + sum(map(len, o)) for a, b, o in nexts)
    print(f"{len(swaps)} swap, {len(foreign)} foreign, {len(nexts)} next-line items; "
          f"{n_req} requests, ~{chars // 3:,} input tokens")
    if args.dry_run:
        return

    # Local baseline on the identical items
    lm = LineScorer()
    res = {"vrabac": {}, "jev": {}}
    for name, items in [("swap", swaps), ("foreign", foreign)]:
        f0, f1 = lm.fluency([a for a, _ in items]), lm.fluency([b for _, b in items])
        res["vrabac"][name] = float(np.mean(f0 > f1))
    top1 = []
    for a, b, others in nexts:
        top1.append(int(np.argmax(lm.pmi([(a, c) for c in [b] + others])[:, 0])) == 0)
    res["vrabac"]["next"] = float(np.mean(top1))

    key = api_key()
    rng = random.Random(0)
    usage = {"input_tokens": 0}
    t0 = time.time()
    with open(OUT / "requests.jsonl", "a") as log:
        for name, items in [("swap", swaps), ("foreign", foreign)]:
            ok, margins = [], []
            for good, bad in items:
                r = ask(key, args.model, LINE_STATE,
                        {"intact": intact_question(good), "corrupted": intact_question(bad)}, log)
                pg, pb = r["answers"]["intact"]["noul"], r["answers"]["corrupted"]["noul"]
                ok.append(pg > pb)            # decision in code: the more intact-looking version
                margins.append(pg - pb)
                usage["input_tokens"] += (r.get("usage") or {}).get("input_tokens", 0)
            res["jev"][name] = float(np.mean(ok))
            res["jev"][name + "_mean_margin"] = float(np.mean(margins))
            print(f"jev {name}: {res['jev'][name]:.3f}", flush=True)
        top1, probs = [], []
        for a, b, others in nexts:
            cands = [b] + list(others)
            order = list(range(len(cands)))
            rng.shuffle(order)
            qs = {f"candidate_{k}": follows_question(cands[i]) for k, i in enumerate(order)}
            r = ask(key, args.model, {"previous_line": a}, qs, log)
            p = {k: r["answers"][k]["noul"] for k in qs}
            true_key = f"candidate_{order.index(0)}"
            top1.append(max(p, key=p.get) == true_key)
            probs.append(p[true_key])
            usage["input_tokens"] += (r.get("usage") or {}).get("input_tokens", 0)
        res["jev"]["next"] = float(np.mean(top1))
        res["jev"]["next_mean_p_true"] = float(np.mean(probs))
    res["jev"]["seconds"] = time.time() - t0
    res["jev"]["input_tokens"] = usage["input_tokens"]
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
