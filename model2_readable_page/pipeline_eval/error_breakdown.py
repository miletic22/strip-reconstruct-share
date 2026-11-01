"""Error breakdown for the final frozen-test run: where are the words a reader does not get, and what is the false text.

Compares the full system (Phase 1 order) with the same Stage 2 on the true order, per word,
and sorts misses and false words by kind. Pile level (multisets), same word rule as run_pipeline.

usage: uv run python model2_readable_page/pipeline_eval/error_breakdown.py
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from lexicon_fix import DIC  # noqa: E402
from run_pipeline import words  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "runs/stage2/final"


def kind(w: str) -> str:
    if any(c.isdigit() for c in w):
        return "number"
    if all("a" <= c <= "z" or c in "čćžšđ" for c in w):
        return "latin"
    return "short (2-3)" if len(w) <= 3 else ("medium (4-7)" if len(w) <= 7 else "long (8+)")


def main():
    gt = json.load(open(ROOT / "runs/stage2/frozen_test/ground_truth.json"))
    ref = sum((words(v["text"]) for k, v in gt["pages"].items() if "#" not in k), Counter())
    hyp = {c: sum((words(t) for t in json.load(open(F / f"frozen_{c}/texts.json")).values()), Counter())
           for c in ("full", "true", "nowords", "nofill", "today")}
    dic = set()
    for n in ("Serbian (Cyrillic).dic", "Serbian (Latin).dic"):
        dic |= {l.strip().lower() for l in open(DIC / n, encoding="utf-8") if l.strip()}
    tot = sum(ref.values())
    out = {"ref_words": tot}
    # recall by kind, each configuration
    by = defaultdict(Counter)
    for w, n in ref.items():
        by[kind(w)]["ref"] += n
        for c, h in hyp.items():
            by[kind(w)][c] += min(n, h[w])
    out["recall_by_kind"] = {k: {"share_of_text": round(v["ref"] / tot, 3),
                                 **{c: round(v[c] / v["ref"], 3) for c in hyp}} for k, v in sorted(by.items())}
    # where the full system's misses come from
    got_full = ref & hyp["full"]; got_true = ref & hyp["true"]
    miss = sum(ref.values()) - sum(got_full.values())
    order_loss = sum(got_true.values()) - sum((got_true & got_full).values())
    out["miss_split"] = {"missed_words": miss, "share_of_text": round(miss / tot, 3),
                         "fixed_by_true_order (order/grouping)": round(order_loss / miss, 3),
                         "missed_even_in_true_order (reading)": round((tot - sum(got_true.values())) / miss, 3)}
    rd = ref - hyp["true"]                                       # reading misses with perfect order
    rk = Counter()
    for w, n in rd.items():
        rk[kind(w)] += n
        rk["in dictionary" if w in dic else "not in dictionary"] += n
    out["reading_misses_by_kind"] = {k: round(v / sum(rd.values()), 3) for k, v in rk.most_common()}
    # false content: words shown that are not in the document
    for c in ("full", "today"):
        fa = hyp[c] - ref
        nf = sum(fa.values())
        real = sum(n for w, n in fa.items() if w in dic)
        out[f"false_words_{c}"] = {"false_words": nf, "per_100_shown": round(100 * nf / sum(hyp[c].values()), 1),
                                    "real_dictionary_words": round(real / nf, 3),
                                    "top": [w for w, _ in fa.most_common(15)]}
    (F / "breakdown/breakdown.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
