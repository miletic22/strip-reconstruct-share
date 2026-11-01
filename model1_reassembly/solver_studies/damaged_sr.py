"""Full solver pipeline on the damaged Serbian test set (data/shred_sr_test_damaged,
simulated, --damage realistic, flips 0.5), scored per damage type with
strip.evaluate_damage.

Pipeline: learned compatibility over 2n views; twin detection from the
compatibility (either-twin policy: twins stay separate pieces, a twin's
neighbour counts as content-correct); break cost (15th percentile of best
scores) so junk and page ends stay unjoined; mixed solve (greedy, GTSP cluster,
GTSP cluster + page grouping with min_sim 0.4); gap flags with width-based
missing counts (A4 = 2480 px). Torn fragments are placed by the 1D solver as
ordinary strips (the 2D prototype needs tear scores and long-range offsets
that the edge model does not provide yet; see the report).

Options (defaults reproduce the original run):
  --name NAME         dataset under data/ (default shred_sr_test_damaged)
  --compat NPZ        compatibility file (default runs/compat/<name>.npz)
  --out JSON          result file (default runs/global_solve/<name>.json)
  --junk JSON         junk rule (strip.junk; thresholds from junk_tune.py): flagged
                      pieces are removed before solving and kept as one-piece chains"""
import argparse, json, sys, time
import numpy as np
from strip.contract import GroundTruth
from strip.evaluate import evaluate
from strip.evaluate_damage import evaluate_damage
from strip.global_solve import (Compat, Settings, detect_twins, gap_flags, global_solve, solve_pages)
from strip import junk as J
from strip.contract import Solution


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="shred_sr_test_damaged")
    ap.add_argument("--compat")
    ap.add_argument("--out")
    ap.add_argument("--junk")
    a = ap.parse_args()
    NAME = a.name
    DS = f"data/{NAME}"
    z = np.load(a.compat or f"runs/compat/{NAME}.npz")
    ids = [str(x) for x in z["ids"]]
    L = z["L"]
    gt = GroundTruth.load(f"{DS}/ground_truth.json")
    sg = np.load(f"runs/global_solve/sig_{NAME}.npz")
    pos = {str(p): k for k, p in enumerate(sg["ids"])}
    o = np.array([pos[p] for p in ids])
    S, W = sg["S"][o], sg["width"][o]
    removed = []
    jinfo = None
    if a.junk:
        rule = json.load(open(a.junk))
        from strip.pieces import load_dataset
        from strip.contract import load_manifest
        ln = {p.id: p.ink.shape[1] for p in load_dataset(DS, load_manifest(DS), workers=8)}
        fl = J.flag(L, True, sg["tint"][o], np.array([ln[p] for p in ids]), rule)
        is_junk = np.array([gt.pieces[p].page_id.startswith("_junk") for p in ids])
        keep = np.where(~fl)[0]
        removed = [ids[k] for k in np.where(fl)[0]]
        jinfo = {"rule": rule, "flagged": int(fl.sum()), "flagged_junk": int((fl & is_junk).sum()),
                 "junk": int(is_junk.sum()), "flagged_real": int((fl & ~is_junk).sum()), "real": int((~is_junk).sum())}
        print("junk rule", json.dumps(jinfo), flush=True)
        L = J.subset(L, keep, True)
        ids = [ids[k] for k in keep]
        S, W = S[keep], W[keep]
    C = Compat.from_dense(L, True)
    t = time.time()
    vt = detect_twins(C, k=10, tau=0.8)
    twins = sorted({tuple(sorted((ids[a // 2], ids[b // 2]))) for a, b in vt if a // 2 != b // 2})
    twin_s = time.time() - t
    best = np.max(np.where(np.isfinite(L), L, -1e9), 1)
    brk = float(np.percentile(best, 15))
    Wv = np.repeat(W, 2)
    out = {"break": brk, "twins_detected": len(twins), "twin_detect_seconds": twin_s, "compat": a.compat,
           "junk_rule": jinfo}
    for name in ["greedy", "tsp-cluster", "tsp-cluster + page grouping"]:
        s = Settings(method="greedy" if name == "greedy" else "tsp", strategy="cluster",
                     break_logodds=brk, time_limit=20)
        t = time.time()
        sol = (solve_pages(ids, L, S, s, W, 2480.0, 0.4, allow_flips=True) if "grouping" in name
               else global_solve(ids, L, True, s))
        sec = time.time() - t
        if removed:
            sol = J.with_singletons(sol, removed)
        idx = {p: k for k, p in enumerate(ids)}
        fl = set(sol.flipped)
        chains = [[2 * idx[p] + (p in fl) for p in c] for c in sol.chains if c[0] in idx]
        g = gap_flags(L, chains, Wv, 2480.0)
        flags = [{"after": ids[f["after"] // 2], "before": ids[f["before"] // 2]} for f in g["flags"]]
        est = int(sum(c["est_missing"] for c in g["chains"] if c["width_based"]))
        ev = evaluate(gt, sol)
        dmg = evaluate_damage(DS, sol, flags, est, twins)
        out[name] = {"seconds": sec, "nb": ev["neighbor_accuracy"], "strict": ev["strict_neighbor_acc"],
                     "page_ari": ev["page_ari"], "join_precision": ev["join_precision"], **dmg}
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "by_damage"}), flush=True)
        print("  by damage", json.dumps({k: (v["n"], round(v["accuracy"], 3)) for k, v in dmg["by_damage"].items()}),
              flush=True)
    json.dump(out, open(a.out or f"runs/global_solve/{NAME}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
