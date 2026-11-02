"""Rescore a shipped texts file without rerunning the pipeline: rebuilds each page image's
document by majority vote over its strips (as run_pipeline.py does) and recomputes word
recall with the same bootstrap. Prints the result and, with --check, compares it with the
result JSON written by the run.

    uv run python model2_readable_page/pipeline_eval/rescore_texts.py \\
        model2_readable_page/results/final/texts/frozen_full.json --check model2_readable_page/results/final/frozen_full.json

--set is the shredded set (default runs/stage2/frozen_test, data release `stage2_frozen_test`);
--chains the Stage 1 solution the page images came from (default results/final/stage1_pages.json;
page images named after true pages need none)."""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORD = re.compile(r"\w+")


def words(s: str) -> Counter:                     # as in run_pipeline.py
    return Counter(w.lower() for w in WORD.findall(s) if len(w) > 1)


def boot_ci(num, den, B=5000, seed=0):            # as in run_pipeline.py
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(seed).integers(0, len(num), (B, len(num)))
    r = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return float(num.sum() / max(den.sum(), 1)), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def doc(page_id: str) -> str:
    return page_id.rsplit("/p", 1)[0].rsplit("_p", 1)[0]


def score(texts: dict, gt: dict, chains: list | None) -> dict:
    pg_of = {p: v["page_id"] for p, v in gt["pieces"].items()}
    doc_of = {}
    for name in texts:
        strips = gt["pages"][name]["strip_ids"] if name in gt["pages"] else chains[int(name[1:])]
        doc_of[name] = Counter(doc(pg_of[s]) for s in strips if s).most_common(1)[0][0]
    ref_doc = defaultdict(Counter)
    for k, v in gt["pages"].items():
        if "#" not in k and v["text"].strip():
            ref_doc[doc(k)] += words(v["text"])
    hyp_doc = defaultdict(Counter)
    for n, t in texts.items():
        hyp_doc[doc_of[n]] += words(t)
    docs = sorted(ref_doc)
    num = [sum((ref_doc[d] & hyp_doc[d]).values()) for d in docs]
    den = [sum(ref_doc[d].values()) for d in docs]
    pile_ref, pile_hyp = sum(ref_doc.values(), Counter()), sum(hyp_doc.values(), Counter())
    return {"docs": len(docs), "doc_recall_pooled": boot_ci(num, den),
            "pile_recall": sum((pile_ref & pile_hyp).values()) / sum(pile_ref.values()),
            "doc_recall": dict(zip(docs, (np.array(num) / np.maximum(den, 1)).round(4).tolist()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts")
    ap.add_argument("--set", default="runs/stage2/frozen_test")
    ap.add_argument("--chains", default="model2_readable_page/results/final/stage1_pages.json")
    ap.add_argument("--check", default="")
    a = ap.parse_args()
    texts = json.loads(Path(a.texts).read_text())
    gt = json.loads((ROOT / a.set / "ground_truth.json").read_text())
    chains = json.loads((ROOT / a.chains).read_text())["chains"]
    r = score(texts, gt, chains)
    p = r["doc_recall_pooled"]
    print(f"{Path(a.texts).name}: document recall {p[0]:.3f} (95% CI {p[1]:.3f}-{p[2]:.3f}) over {r['docs']} docs, "
          f"pile recall {r['pile_recall']:.3f}")
    if a.check:
        ref = json.loads(Path(a.check).read_text())
        same = (np.allclose(ref["doc_recall_pooled"], p) and np.isclose(ref["pile_recall"], r["pile_recall"])
                and ref["doc_recall"] == r["doc_recall"])
        print("matches" if same else "DIFFERS from", a.check)
        raise SystemExit(0 if same else 1)


if __name__ == "__main__":
    main()
