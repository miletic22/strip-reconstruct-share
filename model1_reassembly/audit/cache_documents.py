"""List the source documents in each EdgeNet training cache and check them against the test split.

    uv run python model1_reassembly/audit/cache_documents.py --root . \
        --out model1_reassembly/results/cache_documents.json

`--root` is the folder that holds `runs/deep/cache/*/index.json` and `data/sr_gov_pdfs/{train,test}`.
Documents are compared by PDF stem without the `_pN` page suffix. The held-out rule is the one in
`src/strip/deep/train.py` (`PageStore`): sha1(doc) % 1000 / 1000 < 0.12.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

CACHES = ["sr_v1", "sr_v2", "sr_v3", "sr_v4", "sr_sideways", "sr_sideways_only"]


def doc_of(path: str) -> str:
    return re.sub(r"_p\d+$", "", Path(path).stem)


def held_out(doc: str, frac: float = 0.12) -> bool:
    return int(hashlib.sha1(doc.encode()).hexdigest(), 16) % 1000 / 1000 < frac


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pdfs = a.root / "data/sr_gov_pdfs"
    test = sorted({doc_of(p.name) for p in (pdfs / "test").glob("*.pdf")})
    train = sorted({doc_of(p.name) for p in (pdfs / "train").glob("*.pdf")})
    out = {"rule": "held out if sha1(doc) % 1000 / 1000 < 0.12 (src/strip/deep/train.py)",
           "test_docs": test, "train_docs": train,
           "train_test_overlap": sorted(set(test) & set(train)), "caches": {}}
    for name in CACHES:
        idx = a.root / "runs/deep/cache" / name / "index.json"
        if not idx.exists():
            continue
        entries = json.loads(idx.read_text())
        docs = sorted({e["doc"] for e in entries})
        pdf_docs = {doc_of(e["src"]) for e in entries if e["kind"] == "pdf"}
        pages = Counter(e["doc"] for e in entries)
        ho = [d for d in docs if held_out(d)]
        out["caches"][name] = {
            "pages": len(entries),
            "kinds": dict(Counter(e["kind"] for e in entries)),
            "docs": docs,
            "held_out_docs": ho,
            "n_docs": len(docs),
            "n_held_out_docs": len(ho),
            "n_pages_held_out": sum(pages[d] for d in ho),
            "docs_in_test": sorted(set(docs) & set(test)),
            "pdf_src_docs_in_test": sorted(pdf_docs & set(test)),
            "docs_not_in_train": sorted(set(docs) - set(train)),
        }
        c = out["caches"][name]
        print(f"{name}: {c['pages']} pages, {c['n_docs']} docs ({c['n_held_out_docs']} held out, "
              f"{c['n_pages_held_out']} pages), in test: {len(c['docs_in_test'])}, "
              f"not in train: {len(c['docs_not_in_train'])}")
    print(f"test docs {len(test)}, train docs {len(train)}, overlap {len(out['train_test_overlap'])}")
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
