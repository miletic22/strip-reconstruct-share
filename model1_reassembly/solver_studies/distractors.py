"""Distractor pieces: false-join rate and whether the break cost leaves them unjoined.

Sources: (1) synthetic D2-sized (calibrated, top-1 0.9) plus 20% junk, plain
(scores like non-joins) and blank (+1 log-odds against everything);
(2) real D2 strips plus 150 strips from D1 and 150 from D3 (other bags), with
hand-crafted compatibility computed over the combined pile and mapped by the
D2 logistic map. Mixed pile, TSP and greedy, several break levels."""
import json, sys
from pathlib import Path
import numpy as np
from strip.contract import GroundTruth, load_manifest
from strip.benchmark import page_instances
from strip.evaluate import evaluate
from strip.global_solve import (Settings, add_distractors, distractor_report, global_solve,
                                synthetic_compat, NEG, PageTruth, PieceTruth)

def real_mixed():
    from strip.features import PairFeaturizer, _best_cosine
    from strip.pieces import load_dataset
    cache = Path("runs/global_solve/feat_d2_plus_others.npz")
    rng = np.random.default_rng(0)
    if not cache.exists():
        pieces = []
        for ds, n in [("data/s_isri_ocr", None), ("data/s_marques", 150), ("data/s_cdip", 150)]:
            m = load_manifest(Path(ds))
            if n:
                m = dict(m, pieces=[m["pieces"][k] for k in rng.choice(len(m["pieces"]), n, replace=False)])
            pieces += load_dataset(Path(ds), m, workers=4)
        pf = PairFeaturizer(pieces)
        rows = np.arange(pf.n)
        ncc, _ = _best_cosine(pf.bot, pf.top)
        words, _ = _best_cosine(pf.wbot, pf.wtop)
        np.savez_compressed(cache, ids=np.array([p.id for p in pieces]), ncc=ncc, ncc_words=words)
    z = np.load(cache)
    fit = json.load(open("runs/global_solve/compat_hand_fit.json"))["s_isri_ocr"]
    L = (fit["coef"][0][0] * z["ncc"] + fit["coef"][0][1] * z["ncc_words"] + fit["intercept"]).astype(np.float32)
    np.fill_diagonal(L, -np.inf)
    gt = GroundTruth.load("data/s_isri_ocr/ground_truth.json")
    # piece ids are not unique across datasets: tag the other bags' strips
    ids = [str(x) if k < len(gt.pieces) else f"other{k}:{x}" for k, x in enumerate(z["ids"])]
    junk = [p for p in ids if p not in gt.pieces]
    for j in junk:
        pid = f"JUNK/{j}"
        gt.pieces[j] = PieceTruth(j, "JUNK", pid, 0, 1, False, 0.0, 0.0, 0.0, "unknown", "unknown", 0.0)
        gt.pages[pid] = PageTruth(pid, "JUNK", "", 100, 100, [j])
    return ids, L, gt, set(junk)

def cases():
    gt0 = GroundTruth.load("data/s_isri_ocr/ground_truth.json")
    sizes = [len(t) for t in page_instances(gt0).values()]
    ids, C, gt, _ = synthetic_compat(sizes, 0.9, tail="binormal", seed=3)
    for bias, kind in [(0.0, "plain junk"), (1.0, "blank junk (+1)")]:
        i2, L2, g2, junk = add_distractors(ids, C.dense, gt, len(ids) // 5, bias=bias, seed=2)
        yield f"synthetic + 20% {kind}", i2, L2, g2, junk, [NEG, -10.0, -5.0, 0.0]
    yield "real D2 + 300 strips of D1/D3", *real_mixed(), [NEG, -8.0, -6.0, -4.0]

def main():
    rows = []
    for label, ids, L, gt, junk, breaks in cases():
        for method in ["tsp", "greedy"]:
            for b in breaks:
                sol = global_solve(ids, L, False, Settings(method=method, break_logodds=b, time_limit=20))
                ev = evaluate(gt, sol)
                row = dict(source=label, method=method, brk=b if b > NEG else "none", n=len(ids), n_junk=len(junk),
                           nb_real=ev["neighbor_accuracy"], join_precision=ev["join_precision"],
                           chains=len(sol.chains), **distractor_report(sol, junk))
                rows.append(row)
                print(json.dumps(row), flush=True)
    json.dump(rows, open("runs/global_solve/distractors.json", "w"), indent=1)


if __name__ == "__main__":
    main()
