"""Calibration of the per-join confidence stored in pile solutions (the margin sigmoid of
`strip.global_solve.join_confidence`, `run_pile.py` confidence="margin").

    uv run python model1_reassembly/audit/margin_calibration.py \
        --pile normal data/sr_pile_normal_v2 model1_reassembly/results/pile_solutions/pile_normal_v2_solution.json.gz \
        --pile sideways data/sr_pile_sideways model1_reassembly/results/pile_solutions/pile_sideways_solution.json.gz \
        --pile mixed data/sr_pile_mixed_v2 model1_reassembly/results/pile_solutions/pile_mixed_v2_normal_solution.json.gz \
                    model1_reassembly/results/pile_solutions/pile_mixed_v2_sideways_solution.json.gz \
        --out model1_reassembly/results/pile_margin_calibration.json

A join is right when its two strips are neighbours on the same page in either order (the rule of
`large_piles/pile_ci.py`, which gives the shipped "joins right"). ECE uses the 10 equal bins of
`solver_studies/posterior_learned.py`. Intervals resample whole pages (2000 draws, seed 0)."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from strip.contract import GroundTruth


def ece(conf, ok, bins=10):
    """As posterior_learned.ece."""
    conf, ok = np.asarray(conf), np.asarray(ok, float)
    e, out = 0.0, []
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf >= lo) & ((conf < hi) | (hi == 1))
        if s.any():
            e += s.mean() * abs(conf[s].mean() - ok[s].mean())
            out.append(dict(bin=f"{lo:.1f}-{hi:.1f}", n=int(s.sum()), conf=float(conf[s].mean()),
                            acc=float(ok[s].mean())))
    return float(e), out


def load(path: Path) -> dict:
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def score(pile: Path, sols: list[Path], nboot: int = 2000) -> dict:
    gt = GroundTruth.load(pile / "ground_truth.json")
    page_of, good = {}, set()
    for k, page in enumerate(gt.pages.values()):
        s = [x for x in page.strip_ids if x is not None]
        page_of.update({x: k for x in s})
        good |= set(zip(s, s[1:])) | set(zip(s[1:], s))
    joins = [tuple(j) for f in sols for j in load(f)["joins"]]
    ok = np.array([(a, b) in good for a, b, _ in joins])
    conf = np.array([c for *_, c in joins], float)
    jpage = np.array([page_of[a] for a, *_ in joins])
    e, bins = ece(conf, ok)
    res = {"pile": pile.name, "solutions": [s.name for s in sols], "joins": len(joins),
           "accuracy": float(ok.mean()), "mean_confidence": float(conf.mean()),
           "ece": e, "brier": float(((conf - ok) ** 2).mean()), "auc": float(roc_auc_score(ok, conf)),
           "bins": bins}
    for t in (0.9, 0.99, 0.999):
        s = conf >= t
        res[f"conf_ge_{t}"] = {"n": int(s.sum()), "share": float(s.mean()),
                               "accuracy": float(ok[s].mean()) if s.any() else None,
                               "wrong": int((~ok[s]).sum())}
    P = jpage.max() + 1
    by = [np.flatnonzero(jpage == k) for k in range(P)]
    rng = np.random.default_rng(0)
    E, A = [], []
    for _ in range(nboot):
        j = np.concatenate([by[k] for k in rng.integers(0, P, P)])
        E.append(ece(conf[j], ok[j])[0])
        A.append(roc_auc_score(ok[j], conf[j]))
    res["ece_ci95"] = [float(np.percentile(E, 2.5)), float(np.percentile(E, 97.5))]
    res["auc_ci95"] = [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))]
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pile", nargs="+", action="append", required=True,
                    metavar="ARG", help="name, pile folder, one or more solution files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    out = {}
    for name, pile, *sols in a.pile:
        r = out[name] = score(Path(pile), [Path(s) for s in sols], a.boot)
        print(f"{name}: {r['joins']} joins, acc {r['accuracy']:.4f}, mean conf {r['mean_confidence']:.4f}, "
              f"ECE {r['ece']:.4f} {[round(x, 4) for x in r['ece_ci95']]}, "
              f"AUC {r['auc']:.3f} {[round(x, 3) for x in r['auc_ci95']]}, Brier {r['brier']:.4f}")
        for b in r["bins"]:
            print(f"   {b['bin']}  n={b['n']:6d}  conf={b['conf']:.3f}  acc={b['acc']:.3f}")
        for t in (0.9, 0.99, 0.999):
            c = r[f"conf_ge_{t}"]
            print(f"   conf >= {t}: {c['n']} joins ({c['share']:.3f}), accuracy {c['accuracy']}, wrong {c['wrong']}")
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
