"""Frozen-test word recall without the near-duplicate test pages: test pages whose character
5-gram Jaccard overlap with some training page is at least 0.5 (Model 1's protocol;
results/final/leakage.json, a copy of runs/review/leakage.json written by
model1_reassembly/single_page/review_leakage.py). Their reference words are dropped, and so is
every page image whose strips mostly come from one of them. Writes near_dup_recall.json.

    uv run python model2_readable_page/pipeline_eval/near_dup_recall.py [--set runs/stage2/frozen_test]"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from rescore_texts import ROOT, boot_ci, doc, words

R = ROOT / "model2_readable_page/results/final"
THRESHOLD = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="runs/stage2/frozen_test")
    a = ap.parse_args()
    leak = json.loads((R / "leakage.json").read_text())["worst_test_pages"]
    dups = sorted(e["file"].removesuffix(".pdf") for e in leak if e["max_jaccard"] >= THRESHOLD)
    gt = json.loads((ROOT / a.set / "ground_truth.json").read_text())
    chains = json.loads((R / "stage1_pages.json").read_text())["chains"]
    pg_of = {p: v["page_id"] for p, v in gt["pieces"].items()}
    page = lambda pid: pid.split("/")[0]
    res = {"threshold": THRESHOLD, "near_duplicates": dups, "configs": {}}
    for cfg in ("full", "nofill", "nowords", "today", "true"):
        texts = json.loads((R / f"texts/frozen_{cfg}.json").read_text())
        ref = defaultdict(Counter)
        for k, v in gt["pages"].items():
            if "#" not in k and v["text"].strip() and page(k) not in dups:
                ref[doc(k)] += words(v["text"])
        hyp, dropped = defaultdict(Counter), 0
        for n, t in texts.items():
            strips = [s for s in (gt["pages"][n]["strip_ids"] if n in gt["pages"] else chains[int(n[1:])]) if s]
            if page(Counter(pg_of[s] for s in strips).most_common(1)[0][0]) in dups:
                dropped += 1
                continue
            hyp[Counter(doc(pg_of[s]) for s in strips).most_common(1)[0][0]] += words(t)
        docs = sorted(ref)
        num = [sum((ref[d] & hyp[d]).values()) for d in docs]
        den = [sum(ref[d].values()) for d in docs]
        p = boot_ci(num, den)
        res["configs"][cfg] = {"docs": len(docs), "page_images_dropped": dropped, "doc_recall_pooled": p}
        print(f"frozen_{cfg}: document recall {p[0]:.3f} (95% CI {p[1]:.3f}-{p[2]:.3f}) over {len(docs)} docs, "
              f"{dropped} page images dropped")
    (R / "near_dup_recall.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
