"""Near-duplicates of the fresh blind pages in every earlier corpus, by the measure of
single_page/review_leakage.py: the maximum character-5-gram Jaccard of a page's normalised text
against any earlier page (>= 0.5 counts as a near-duplicate, as for the earlier test set).

    uv run python model1_reassembly/fresh_docs/near_dups.py data/sr_fresh model1_reassembly/results/fresh_docs_near_dups.json

Earlier corpora: data/sr_gov_pdfs/{train,test}, data/sr_pile10k_pdfs, data/train_pdfs. Also gives the
blind-test precision and found pooled over all settings without the documents that have a
near-duplicate page (fresh_docs/review_analyses.load_heap)."""
import json
import sys
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model1_reassembly/single_page"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_leakage import page_text, shingles  # noqa: E402
from review_analyses import SETTINGS, load_heap  # noqa: E402

EARLIER = ["data/sr_gov_pdfs/train", "data/sr_gov_pdfs/test", "data/sr_pile10k_pdfs", "data/train_pdfs"]
THRESH = 0.5


def texts(paths):
    out = {}
    for p in paths:
        try:
            out[p] = shingles(page_text(p)[0])
        except (RuntimeError, IndexError, pymupdf.FileDataError):
            continue
    return out


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    blind = texts(sorted((ROOT / "data/sr_fresh_pdfs").glob("*.pdf")))
    earlier = texts([p for d in EARLIER for p in sorted((ROOT / d).rglob("*.pdf"))])
    E = list(earlier.items())
    best = {}
    for p, s in blind.items():
        if not s:
            continue
        j = [(len(s & t) / len(s | t), q) for q, t in E if t]
        v, q = max(j)
        best[p.stem] = {"jaccard": round(v, 3), "closest": str(Path(q).relative_to(ROOT))}
    dup_docs = {k.rsplit("_p", 1)[0] for k, v in best.items() if v["jaccard"] >= THRESH}
    J, T = [], []
    for s in SETTINGS:
        for k in range(4):
            h = load_heap(root, s, f"heap{k}")
            J += h["J"]
            T += h["T"]
    keep = lambda d: d not in dup_docs
    res = {"pages": len(best), "earlier_pages": len(E), "threshold": THRESH,
           "pages_at_or_over": sum(v["jaccard"] >= THRESH for v in best.values()),
           "documents_with_one": len(dup_docs),
           "jaccard_quantiles": {q: float(np.quantile([v["jaccard"] for v in best.values()], q)) for q in (0.5, 0.9, 0.99, 1.0)},
           "precision_all": float(np.mean([j["ok"] for j in J])), "found_all": float(np.mean([t["found"] for t in T])),
           "precision_without": float(np.mean([j["ok"] for j in J if keep(j["doc"])])),
           "found_without": float(np.mean([t["found"] for t in T if keep(t["doc"])])),
           "near_duplicates": {k: v for k, v in best.items() if v["jaccard"] >= THRESH}}
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print({k: v for k, v in res.items() if k != "near_duplicates"})


if __name__ == "__main__":
    main()
