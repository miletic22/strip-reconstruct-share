"""Tune the simulator's tear line to the real shreds' cut-edge statistics.

    uv run python model1_reassembly/physical_tests/tune_tear.py            # grid -> runs/physical/tear_grid.json

Targets: the mean of D3 (data/s_cdip) and D2 (data/s_isri_ocr) in
runs/physical/contour_stats.json — per-edge roughness and the correlation of the two
edges of one cut, at three scales (model1_reassembly/physical_tests/contour_stats.py). Each candidate
setting shreds the same 16 training-side pages (normal feed, the paper's 4 mm test
settings otherwise), and its statistics are compared to the targets: squared error of
the correlations plus squared relative error of the roughness. No sideways set and no
reconstruction result is used."""

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]
import itertools
import json
import shutil
from dataclasses import fields
from pathlib import Path

import numpy as np

from strip.shredder import Params, shred

STATS = json.loads(Path("runs/physical/contour_stats.json").read_text())
KEYS = ["corr_4", "corr_16", "corr_64", "rms_4", "rms_16", "rms_64"]
TARGET = {k: (STATS["s_cdip"][k] + STATS["s_isri_ocr"][k]) / 2 for k in KEYS}
WORK = Path("runs/physical/tear_tune")
GRIDS = [  # round 1 (coarse), round 2 (refined around round 1's best)
    {"fray_shared_px": [1.2, 2.0, 3.0], "fray_shared_len": [60.0, 120.0], "fray_loss_px": [1.6, 0.8]},
    {"fray_shared_px": [2.2, 2.6], "fray_shared_len": [30.0, 45.0], "fray_mid_px": [0.7, 0.35], "fray_loss_px": [0.8]},
    # round 3: same correlation at real roughness (less independent fibre loss and jaggedness)
    {"fray_shared_px": [1.6, 1.9], "fray_shared_len": [40.0], "fray_mid_px": [0.35], "fray_hf_px": [0.3, 0.55],
     "fray_loss_px": [0.4]},
]


def loss(st: dict) -> float:
    return float(sum((st[k] - TARGET[k]) ** 2 for k in KEYS if k.startswith("corr")) +
                 sum(((st[k] - TARGET[k]) / TARGET[k]) ** 2 for k in KEYS if k.startswith("rms")))


def main() -> None:
    import sys
    from contour_stats import stats
    g = json.loads(Path("runs/deep/sr_test_4mm/generator_params.json").read_text())
    base = Params(**{k: v for k, v in g.items() if k in {f.name for f in fields(Params)}})
    pdfs = sorted(Path("data/sr_gov_pdfs/train").glob("*.pdf"))[::32][:16]
    old = json.loads(Path("runs/physical/tear_grid.json").read_text())["grid"] if Path("runs/physical/tear_grid.json").exists() else []
    done = {json.dumps(r["params"], sort_keys=True) for r in old}
    res = list(old)
    for over in (dict(zip(G, v)) for G in GRIDS for v in itertools.product(*G.values())):
        if json.dumps(over, sort_keys=True) in done:
            continue
        p = Params(**{**{f.name: getattr(base, f.name) for f in fields(Params)}, **over})
        p.seed = 5
        out = WORK / "_".join(f"{k}{v}" for k, v in over.items())
        if not (out / "ground_truth.json").exists():
            shutil.rmtree(out, ignore_errors=True)
            shred(pdfs, out, p, 8, "none")
        st = stats(out, None)
        res.append({"params": over, "stats": st, "loss": round(loss(st), 4)})
        print(json.dumps(res[-1]), flush=True)
        Path("runs/physical/tear_grid.json").write_text(json.dumps({"target": TARGET, "grid": res}, indent=1))
    res.sort(key=lambda r: r["loss"])
    Path("runs/physical/tear_grid.json").write_text(json.dumps({"target": TARGET, "grid": res}, indent=1))
    print("best", json.dumps(res[0]))


if __name__ == "__main__":
    main()
