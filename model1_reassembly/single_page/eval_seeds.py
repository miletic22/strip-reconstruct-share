"""Evaluate one EdgeNet training seed exactly as seed 0 was (runs/deep/s0tta), and
summarise seeds (docs/evaluation_protocol.md: >= 3 seeds, mean and spread).

    uv run python model1_reassembly/single_page/eval_seeds.py run --seed 1 [--stage calibrate|bench|all]
    uv run python model1_reassembly/single_page/eval_seeds.py summary --seeds 0 1 2
    # another model (e.g. EdgeNet v2) through the same procedure, raw scores included:
    uv run python model1_reassembly/single_page/eval_seeds.py run --seed 0 --stage all --raw \
        --edgenet models/deep/edgenet_s0_v2.pt --caches runs/deep/cache/sr_v4 --out-dir runs/deep/s0tta_v2

Reconstruction of the (unsaved) seed-0 pipeline, from runs/deep/eval_s0tta.log and
the fields of runs/deep/s0tta/calibration.json:
  0. raw scores (done earlier, per set):
       python -m strip.deep.compat <dataset> runs/deep/s{seed}tta/<set>_raw.npz \
           --edgenet models/deep/edgenet_s{seed}.pt --calibration <none>
     (mirror TTA on; no calibration file, so L = S_edge + prior)
  1. calibration (GPU: scores 6 synthetic sets of 20 validation pages):
       python -m strip.deep.calibrate --cache runs/deep/cache/sr_v1 runs/deep/cache/sr_v2 \
           --edgenet models/deep/edgenet_s{seed}.pt --out runs/deep/s{seed}tta/calibration.json \
           --dev data/s_cdip runs/deep/s{seed}tta/s_cdip_raw.npz
     (defaults: --pages 20 --sets 6 --val-frac 0.12, TTA on; sr_v1 + sr_v2 is the
     cache the EdgeNets were trained on: 2902 train / 348 val pages, 15 val docs)
  2. per set: compat.recalibrate(<set>_raw.npz -> <set>.npz) with that calibration
     (CPU; the calibrated npz goes to a temporary directory, its stem names the row)
  3. per set: python -m strip.deep.bench <dataset> <set>.npz --mixed \
           --out runs/deep/s{seed}tta/bench_<set>.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs/deep"
CACHES = [Path("runs/deep/cache/sr_v1"), Path("runs/deep/cache/sr_v2")]
DATASETS = {
    # relative to ROOT (commands run there), as written into bench_*.json "dataset"
    "s_cdip": Path("data/s_cdip"),
    "s_marques": Path("data/s_marques"),
    "s_isri_ocr": Path("data/s_isri_ocr"),
    "sr_test_4mm": Path("runs/deep/sr_test_4mm"),
    "sr_test_5.8mm": Path("runs/deep/sr_test_5.8mm"),
}
ENV = {**os.environ, "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.5", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.4"}


def sh(*args) -> None:
    cmd = [sys.executable, *map(str, args)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT, env=ENV)


def raw(edgenet: Path, raw_dir: Path, sets: list[str]) -> None:
    """Uncalibrated scores (mirror TTA on), step 0 above."""
    for name in sets:
        out = raw_dir / f"{name}_raw.npz"
        if not out.exists():
            sh("-m", "strip.deep.compat", DATASETS[name], out, "--edgenet", edgenet, "--calibration", "none")


def calibrate(seed: int, out_dir: Path, edgenet: Path | None = None, caches=None, raw_dir: Path | None = None) -> Path:
    raw_dir = raw_dir or Path(f"runs/deep/s{seed}tta")
    out = out_dir / "calibration.json"
    sh("-m", "strip.deep.calibrate", "--cache", *(caches or CACHES), "--edgenet",
       edgenet or f"models/deep/edgenet_s{seed}.pt",
       "--out", out, "--dev", DATASETS["s_cdip"], raw_dir / "s_cdip_raw.npz")
    return out


def bench(seed: int, out_dir: Path, calib: Path, sets: list[str], raw_dir: Path | None = None) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from strip.deep.compat import recalibrate
    raw_dir = raw_dir or RUNS / f"s{seed}tta"
    with tempfile.TemporaryDirectory(prefix=f"eval_s{seed}_") as tmp:
        for name in sets:
            raw = raw_dir / f"{name}_raw.npz"
            if not raw.exists():
                print(f"skip {name}: no {raw}", flush=True)
                continue
            cal_npz = Path(tmp) / f"{name}.npz"
            recalibrate(raw, cal_npz, calib)
            sh("-m", "strip.deep.bench", DATASETS[name], cal_npz, "--mixed", "--out", out_dir / f"bench_{name}.json")
            cal_npz.unlink()


# ------------------------------------------------------------------ summary

def metrics(bench_json: Path, cal_json: Path) -> dict:
    row = next(iter(json.loads(bench_json.read_text())["rows"].values()))
    mt = row["mixed_tsp"]
    return {
        "same1": row["standalone"]["same1"],
        "all1": row["standalone"]["all1"],
        "single_greedy_mean": row["single_greedy"]["mean"],
        "single_tsp_mean": row["single_tsp"]["mean"],
        "single_tsp_sd": row["single_tsp"]["sd"],
        "single_tsp_ci95": row["single_tsp"]["ci95"],
        "mixed_neighbor_accuracy": mt["neighbor_accuracy"],
        "ece_top5": row["calibration"]["top5_per_row"]["ece"],
        "ece_all_pairs": row["calibration"]["all_pairs"]["ece"],
        "review_99": mt["review"]["review_for_0.99"],
        "review_999": mt["review"]["review_for_0.999"],
        "review_solver_conf_99": mt["review_solver_conf"]["review_for_0.99"],
        "review_solver_conf_999": mt["review_solver_conf"]["review_for_0.999"],
        "calibration_heldout_ece": json.loads(cal_json.read_text())["edge"]["heldout"]["ece"],
    }


def summary(seeds: list[int], sets: list[str], out: Path) -> dict:
    res = {"seeds": seeds,
           "note": "mean and sd (ddof=1) across seeds; ece_top5 = ECE of sigmoid(L) over each row's top-5 "
                   "(bench calibration.top5_per_row); review_* = share of mixed-pile joins to review, "
                   "ordered by calibrated L (bench mixed_tsp.review)",
           "sets": {}}
    for name in sets:
        per = {}
        for s in seeds:
            b = RUNS / f"s{s}tta" / f"bench_{name}.json"
            if b.exists():
                per[f"s{s}"] = metrics(b, RUNS / f"s{s}tta" / "calibration.json")
        agg = {}
        if per:
            for k, v0 in next(iter(per.values())).items():
                if isinstance(v0, list):
                    continue
                v = np.array([p[k] for p in per.values()], float)
                agg[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                          "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}
        res["sets"][name] = {"per_seed": per, "across_seeds": agg}
    out.write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--stage", choices=["calibrate", "bench", "all"], default="all")
    r.add_argument("--out-dir", type=Path, help="default runs/deep/s{seed}tta")
    r.add_argument("--calibration", type=Path, help="bench with this calibration instead of <out-dir>/calibration.json")
    r.add_argument("--sets", nargs="+", default=["s_cdip", "s_marques", "s_isri_ocr", "sr_test_4mm"])
    r.add_argument("--edgenet", type=Path, help="default models/deep/edgenet_s{seed}.pt")
    r.add_argument("--caches", type=Path, nargs="+", help="calibration caches (default sr_v1 sr_v2)")
    r.add_argument("--raw", action="store_true", help="first compute missing raw scores into --out-dir")
    s = sub.add_parser("summary")
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--sets", nargs="+", default=["s_cdip", "s_marques", "s_isri_ocr", "sr_test_4mm"])
    s.add_argument("--out", type=Path, default=RUNS / "seeds_summary.json")
    a = ap.parse_args()
    if a.cmd == "summary":
        summary(a.seeds, a.sets, a.out)
        return
    out_dir = a.out_dir or RUNS / f"s{a.seed}tta"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = None
    if a.raw:
        raw_dir = out_dir
        raw(a.edgenet or Path(f"models/deep/edgenet_s{a.seed}.pt"), raw_dir, sorted(set(a.sets) | {"s_cdip"}))
    if a.stage in ("calibrate", "all"):
        calibrate(a.seed, out_dir, a.edgenet, a.caches, raw_dir)
    if a.stage in ("bench", "all"):
        bench(a.seed, out_dir, a.calibration or out_dir / "calibration.json", a.sets, raw_dir)


if __name__ == "__main__":
    main()
