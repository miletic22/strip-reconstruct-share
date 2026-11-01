"""Front-only vs both sides on a duplex test set, split by whether the back is printed.

    uv run python model1_reassembly/single_page/duplex_eval.py runs/duplex/sr_test_4mm_duplex runs/duplex/front.npz \
        runs/duplex/duplex.npz [out.json]

Single-page protocol (each sheet solved alone, upright, TSP), as strip.deep.bench. The
back's page is recovered by the same order reversed, so its adjacency accuracy is the
front's. Paired comparison per sheet: mean difference, bootstrap 95% interval and a
Wilcoxon signed-rank test, over sheets and, since sheets of one document share
publisher, template and layout, over documents (a bootstrap that resamples whole
documents, and a Wilcoxon test on per-document mean gains)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from strip.contract import GroundTruth
from strip.global_solve import Compat, Settings, single_page_eval


def per_page(ds: Path, npz: Path) -> dict[str, float]:
    z = np.load(npz)
    ids = [str(x) for x in z["ids"]]
    L = np.where(np.isfinite(z["L"]), z["L"], -1e4).astype(np.float64)
    gt = GroundTruth.load(ds / "ground_truth.json")
    r = single_page_eval(gt, ids, Compat.from_dense(L, False), Settings(method="tsp", time_limit=5.0))
    return {k: float(v) for k, v in r["per_page"].items()}


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    d = b - a
    boot = np.random.default_rng(0).choice(d, (5000, len(d))).mean(1)
    nz = d[d != 0]
    return {"n": int(len(d)), "front": round(100 * a.mean(), 2), "duplex": round(100 * b.mean(), 2),
            "gain": round(100 * d.mean(), 2),
            "gain_ci95": [round(100 * float(np.percentile(boot, q)), 2) for q in (2.5, 97.5)],
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "same": int((d == 0).sum()),
            "perfect_front": int((a == 1).sum()), "perfect_duplex": int((b == 1).sum()),
            "wilcoxon_p": float(wilcoxon(nz).pvalue) if len(nz) > 5 else None}


def by_document(pages: list[str], a: np.ndarray, b: np.ndarray) -> dict:
    d = 100 * (b - a)
    doc = np.array([p.split("/")[0].rsplit("_", 1)[0] for p in pages])
    docs = sorted(set(doc))
    idx = {k: np.where(doc == k)[0] for k in docs}
    rng = np.random.default_rng(0)
    boot = [d[np.concatenate([idx[k] for k in rng.choice(docs, len(docs))])].mean() for _ in range(20000)]
    dm = np.array([d[idx[k]].mean() for k in docs])
    nz = dm[dm != 0]
    return {"n_documents": len(docs), "gain_ci95_documents": [round(float(np.percentile(boot, q)), 2) for q in (2.5, 97.5)],
            "documents_better": int((dm > 0).sum()), "documents_worse": int((dm < 0).sum()),
            "wilcoxon_p_documents": float(wilcoxon(nz).pvalue) if len(nz) > 5 else None}


def main():
    ds, fz, dz = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out = Path(sys.argv[4]) if len(sys.argv) > 4 else dz.with_name("duplex_eval.json")
    backs = json.loads((ds / "ground_truth.json").read_text())["backs"]
    f, d = per_page(ds, fz), per_page(ds, dz)
    pages = sorted(f)
    printed = np.array([backs.get(p, {}).get("page_id") is not None for p in pages])
    a, b = np.array([f[p] for p in pages]), np.array([d[p] for p in pages])
    res = {"all": {**paired(a, b), **by_document(pages, a, b)}, "back_printed": paired(a[printed], b[printed]),
           "back_blank": paired(a[~printed], b[~printed]),
           "per_page": {p: {"front": f[p], "duplex": d[p], "back": backs.get(p, {}).get("page_id")} for p in pages}}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_page"}, indent=1))


if __name__ == "__main__":
    main()
