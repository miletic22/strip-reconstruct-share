"""BCa bootstrap intervals for the paired comparisons with the best published results
(seed 0 with mirror TTA against SIB18 on D1 and CVPR20 on D2), next to the percentile
intervals of runs/h2h/h2h.json, whose bounds sit close to zero on D2.

    uv run python model1_reassembly/single_page/h2h_bca.py [out.json]"""

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
import h2h_paixao as H  # noqa: E402


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/h2h/bca.json")
    res = {}
    for name, method in [("s_marques", "sib18"), ("s_isri_ocr", "cvpr20")]:
        pub, _ = H.published_per_page(name, method)
        ours = json.loads(Path(f"runs/h2h/out/ours_s0_{name}.json").read_text())["per_page"]
        keys = sorted(set(pub) & set(ours))
        d = 100 * np.array([ours[k] - pub[k] for k in keys])
        bca = stats.bootstrap((d,), np.mean, n_resamples=20000, method="BCa", random_state=0).confidence_interval
        res[name] = {"against": method, "n_pages": len(keys), "mean_diff": round(float(d.mean()), 3),
                     "bca95_ci": [round(float(bca.low), 2), round(float(bca.high), 2)],
                     "mde_80": round(float(2.8 * d.std(ddof=1) / np.sqrt(len(d))), 2)}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
