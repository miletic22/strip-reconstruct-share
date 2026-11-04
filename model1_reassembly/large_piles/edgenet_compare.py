"""EdgeNet v1 against r2 on the dev measures of the choice rule (docs/robustness_frozen.md).

    uv run python model1_reassembly/large_piles/edgenet_compare.py <out.json>

Reads runs/robust/edgecmp/<model>/<pile>_sparse.npz (strip.scale on each dev pile, the model's
own calibration) and runs/robust/edgenet/<model>/bench_s_cdip.json (eval_seeds.py), for
models v1_s{0,1,2} and r2_s{0,1,2}. Writes per model and pile the shortlist statistics
(shortlist_stats.py), and per arm the seed mean and spread of:
  dev_normal_top1   edge top-1, mean over dev_n1, dev_n2, dev_n3, dev_nmulti   (decides)
  d3_single_tsp     S-CDIP single-page accuracy, TSP solver                    (decides)
  dev_sideways_top1, d3_same1                                                 (reported)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shortlist_stats import stats  # noqa: E402

NORMAL = ["dev_n1", "dev_n2", "dev_n3", "dev_nmulti"]
SIDEWAYS = ["dev_s1", "dev_s2", "dev_s3", "dev_smulti"]
RUNS = Path("runs/robust")


def main() -> None:
    out = Path(sys.argv[1])
    res = {"models": {}, "arms": {}}
    for arm in ("v1", "r2"):
        per = {}
        for s in range(3):
            name = f"{arm}_s{s}"
            m = {"piles": {}}
            for pile in NORMAL + SIDEWAYS:
                f = RUNS / "edgecmp" / name / f"{pile}_sparse.npz"
                if f.exists():
                    m["piles"][pile] = stats(Path("data/sr_robust") / pile, f)
            b = RUNS / "edgenet" / name / "bench_s_cdip.json"
            if b.exists():
                row = json.loads(b.read_text())["rows"]["s_cdip:edgenet"]
                m["d3_single_tsp"] = row["single_tsp"]["mean"]
                m["d3_same1"] = row["standalone"]["same1"]
            top = lambda piles: (float(np.mean([m["piles"][p]["top1"] for p in piles]))
                                 if all(p in m["piles"] for p in piles) else None)
            m["dev_normal_top1"], m["dev_sideways_top1"] = top(NORMAL), top(SIDEWAYS)
            res["models"][name] = m
            per[name] = m
        agg = {}
        for k in ("dev_normal_top1", "d3_single_tsp", "dev_sideways_top1", "d3_same1"):
            v = [m.get(k) for m in per.values()]
            if all(x is not None for x in v):
                agg[k] = {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4),
                          "per_seed": [round(x, 4) for x in v]}
        res["arms"][arm] = agg
    a, b = res["arms"].get("v1", {}), res["arms"].get("r2", {})
    if all(k in a and k in b for k in ("dev_normal_top1", "d3_single_tsp")):
        res["r2_beats_v1"] = {k: b[k]["mean"] > a[k]["mean"] for k in ("dev_normal_top1", "d3_single_tsp")}
        res["keep_r2"] = all(res["r2_beats_v1"].values())
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"arms": res["arms"], **{k: res[k] for k in ("r2_beats_v1", "keep_r2") if k in res}}, indent=1))


if __name__ == "__main__":
    main()
