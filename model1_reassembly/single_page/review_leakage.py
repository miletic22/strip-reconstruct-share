"""Review check: leakage between data/sr_gov_pdfs/train and test.

1. Publisher overlap (sources.csv): is the split publisher-held-out?
2. Near-duplicate text: for every test page, the maximum character-5-gram
   Jaccard against any train page, and the share of its text lines (>= 20
   letters, normalised) that occur verbatim on some train page (boilerplate /
   templates). Also the same statistic train-vs-train across documents for
   reference.
Output: runs/review/leakage.json. CPU only, ~1 min.

    uv run python model1_reassembly/single_page/review_leakage.py
"""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/sr_gov_pdfs"


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[\d.,:;()\-–/]", " ", s.lower())).strip()


def page_text(path):
    with pymupdf.open(path) as d:
        t = d[0].get_text()
    lines = [norm(l) for l in t.splitlines()]
    lines = [l for l in lines if sum(c.isalpha() for c in l) >= 20]
    return norm(t), lines


def shingles(t, k=5):
    return {t[i:i + k] for i in range(max(0, len(t) - k + 1))}


def main():
    rows = list(csv.DictReader(open(D / "sources.csv")))
    info = {}
    for r in rows:
        p = D / r["split"] / r["file"]
        if not p.exists():
            continue
        t, lines = page_text(p)
        info[r["file"]] = dict(split=r["split"], pub=r["publisher"], doc=r["sha256"], genre=r["genre"],
                               sh=shingles(t), lines=set(lines), script=r["script"])
    tr = {k: v for k, v in info.items() if v["split"] == "train"}
    te = {k: v for k, v in info.items() if v["split"] == "test"}
    pubs_tr = Counter(v["pub"] for v in tr.values())
    pubs_te = Counter(v["pub"] for v in te.values())
    line_index = defaultdict(set)
    for k, v in tr.items():
        for l in v["lines"]:
            line_index[l].add(v["doc"])

    def stats(pages, ref, exclude_same_doc):
        out = []
        for k, v in pages.items():
            best, arg = 0.0, None
            for k2, v2 in ref.items():
                if k2 == k or (exclude_same_doc and v2["doc"] == v["doc"]):
                    continue
                inter = len(v["sh"] & v2["sh"])
                if not inter:
                    continue
                j = inter / len(v["sh"] | v2["sh"])
                if j > best:
                    best, arg = j, k2
            shared = [l for l in v["lines"] if line_index[l] - {v["doc"]}]
            out.append(dict(file=k, pub=v["pub"], max_jaccard=round(best, 3), nearest=arg,
                            nearest_pub=ref[arg]["pub"] if arg else None,
                            n_lines=len(v["lines"]),
                            share_lines_verbatim_in_train=round(len(shared) / max(len(v["lines"]), 1), 3)))
        return out

    te_stats = stats(te, tr, False)
    rng = np.random.default_rng(0)
    sample = dict(list(tr.items())[i] for i in rng.choice(len(tr), 80, replace=False))
    tr_stats = stats(sample, tr, True)

    def summ(s):
        j = np.array([x["max_jaccard"] for x in s])
        v = np.array([x["share_lines_verbatim_in_train"] for x in s])
        return {"n": len(s), "max_jaccard_median": float(np.median(j)), "max_jaccard_p90": float(np.percentile(j, 90)),
                "pages_jaccard_ge_0.5": int((j >= 0.5).sum()), "pages_jaccard_ge_0.8": int((j >= 0.8).sum()),
                "verbatim_line_share_median": float(np.median(v)),
                "pages_ge_50pct_lines_verbatim": int((v >= 0.5).sum())}

    res = {
        "publishers_train": len(pubs_tr), "publishers_test": len(pubs_te),
        "test_publishers_also_in_train": sorted(set(pubs_te) & set(pubs_tr)),
        "test_publishers_not_in_train": sorted(set(pubs_te) - set(pubs_tr)),
        "test_pages": len(te), "test_docs": len({v['doc'] for v in te.values()}),
        "train_pages": len(tr), "train_docs": len({v['doc'] for v in tr.values()}),
        "test_vs_train": summ(te_stats),
        "train_vs_other_train_docs_sample": summ(tr_stats),
        "worst_test_pages": sorted(te_stats, key=lambda x: -x["max_jaccard"])[:12],
    }
    out = ROOT / "runs/review/leakage.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "worst_test_pages"}, indent=1, ensure_ascii=False))
    for x in res["worst_test_pages"]:
        print(x)


if __name__ == "__main__":
    main()
