"""Tippett curves for the journal figure, from the same scores and code as the baseline figure.

Run from the development repo (it holds runs/ and data/), with this repository's environment,
under run_pool (SHARE_REPO = this repository's root; RAW_DIR = the run folder with the scores):
    cd "$DEV_REPO" && RAW_DIR=runs/robust/edgenet/r2_s0 \
      PYTHONPATH="$SHARE_REPO/model1_reassembly/single_page" \
      "$SHARE_REPO/.venv/bin/python" "$SHARE_REPO/paper/journal/tools/tippett_data.py" "$SHARE_REPO/paper/journal/generated"

It repeats model1_reassembly/single_page/forensic_lr.py for D3, D1 and D2 only (same recalibration,
same trials, same D3-fitted same-page map), writes the curves as .dat files for pgfplots, and checks
the recalibrated C_llr against model1_reassembly/results/forensic_lr_r2.json before writing."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

import forensic_lr as F  # share repo: model1_reassembly/single_page/forensic_lr.py

out = Path(sys.argv[1])
ref = json.load(open(Path(__file__).resolve().parents[3] / "model1_reassembly/results/forensic_lr_r2.json"))
page = {}
with tempfile.TemporaryDirectory() as tmp:
    for name, ds, npz, recal in F.SETS[:3]:
        cal = Path(tmp) / Path(npz).name
        F.recalibrate(Path(npz), cal, F.CAL)
        z = np.load(cal)
        l1, _, l2p = F.trials(Path(ds), z["llr"].astype(np.float64), [str(x) for x in z["ids"]])
        page[name] = (l1, l2p)
l1, l2 = page["D3 (dev)"]
lr = LogisticRegression(C=1e6, class_weight="balanced").fit(np.r_[l1, l2][:, None], np.r_[np.ones(len(l1)), np.zeros(len(l2))])
a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])
x = np.linspace(-8, 8, 321)
for name, tag in (("D1", "one"), ("D2", "two")):
    l1, l2 = (a * v + b for v in page[name])
    c = F.cllr(l1, l2)
    want = ref[name]["same_page_recal"]["cllr"]
    assert abs(c - want) < 5e-4, (name, c, want)
    l1, l2 = l1 / np.log(10), l2 / np.log(10)
    with open(out / f"tippett_{tag}.dat", "w") as f:
        f.write("x h1 h2\n")
        for t in x:
            f.write(f"{t:.3f} {(l1 >= t).mean():.5f} {(l2 >= t).mean():.5f}\n")
    print(name, "cllr", round(c, 4), "ref", want)
