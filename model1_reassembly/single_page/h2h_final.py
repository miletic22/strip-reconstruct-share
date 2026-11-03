"""Paired per-page comparisons of the final edge model (r2, seed 0 and the three-seed page mean, mirror
TTA, TSP) with the best published results (SIB18 on D1, CVPR20 on D2) and with the released CVPR20
model re-run under our protocol (theirs_rerun of h2h_paixao.py), as h2h_paixao.paired does for v1.

    uv run python model1_reassembly/single_page/h2h_final.py <h2h_dir> <out.json>

<h2h_dir> holds out/cvpr20_<set>.json and ext/deeprec-cvpr20/results (runs/h2h of the main checkout).
Our per-page accuracies come from runs/robust/edgenet/r2_s<N>/bench_<set>.json (pages in the order of
strip.benchmark.page_instances). Differences are in accuracy points, ours minus theirs; intervals are
percentile and BCa bootstraps over pages (20,000 resamples)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h2h_paixao as H  # noqa: E402
from strip.benchmark import page_instances  # noqa: E402

BEST = {"s_marques": "sib18", "s_isri_ocr": "cvpr20"}


def ours(name: str, seed: int) -> dict:
    keys = list(page_instances(H.gt_of(name)).keys())
    row = list(json.loads(Path(f"runs/robust/edgenet/r2_s{seed}/bench_{name}.json").read_text())["rows"].values())[0]
    return dict(zip(keys, row["single_tsp"]["per_page"]))


def compare(a: dict, b: dict) -> dict:
    r = H.paired(a, b)
    keys = sorted(set(a) & set(b))
    d = 100 * np.array([a[k] - b[k] for k in keys])
    if np.any(d != 0):
        bca = stats.bootstrap((d,), np.mean, n_resamples=20000, method="BCa", random_state=0).confidence_interval
        r["bca95_ci"] = [round(float(bca.low), 3), round(float(bca.high), 3)]
    return r


def main():
    h2h, out = Path(sys.argv[1]), Path(sys.argv[2])
    H.EXT = h2h / "ext/deeprec-cvpr20/results"
    res = {}
    for name in ("s_marques", "s_isri_ocr"):
        s0 = ours(name, 0)
        mean3 = {k: np.mean([ours(name, s)[k] for s in (0, 1, 2)]) for k in s0}
        pub, _ = H.published_per_page(name, BEST[name])
        rerun = {k: v["accuracy"] for k, v in json.loads((h2h / f"out/cvpr20_{name}.json").read_text())["pages"].items()}
        res[name] = {"best_published": BEST[name],
                     "s0_vs_published": compare(s0, pub), "s0_vs_rerun": compare(s0, rerun),
                     "seedmean_vs_published": compare(mean3, pub), "seedmean_vs_rerun": compare(mean3, rerun)}
        for k, v in res[name].items():
            if isinstance(v, dict):
                print(name, k, v["mean_a"], v["mean_b"], v["mean_diff"], v["boot95_ci"], v.get("bca95_ci"),
                      f"wilcoxon p {v['wilcoxon_p']}", f"{v['better']}/{v['worse']}/{v['same']}")
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
