"""Fill each real D2 page with the cross-validation fold model that never trained on it
(runs/stage2/fill_cv/fold*), for an unbiased readability check with eval_d2.py.
Writes <out>/<page>_p0_filled_grey.png. Fold membership as in fill_cv_d2.sh (page k -> fold k % 5)."""

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]
import glob
import sys
from pathlib import Path

import cv2
import torch
from fill_train import ROOT, UNet, fill_page  # noqa: E402
from strip.weights import torch_load  # noqa: E402

out = ROOT / "model2_readable_page/out_fill_d2_cv"
out.mkdir(parents=True, exist_ok=True)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
pages = sorted(Path(f).name[:-7] for f in glob.glob(str(ROOT / "data/stage2_fill/d2/*_in.png")))
models = {}
for k, p in enumerate(pages):
    fold = k % 5
    if fold not in models:
        m = UNet(); m.load_state_dict(torch_load(ROOT / f"runs/stage2/fill_cv/fold{fold}/fill.pt"))
        models[fold] = m.to(dev).eval()
    a4 = ROOT / "model2_readable_page/out_a4_d2"
    img = cv2.imread(str(a4 / f"{p}_p0_a4_fit.png"), 0); cov = cv2.imread(str(a4 / f"{p}_p0_a4_cover.png"), 0)
    filled, _ = fill_page(models[fold], img, cov, dev)
    cv2.imwrite(str(out / f"{p}_p0_filled_grey.png"), filled)
    print(p, "fold", fold, flush=True)
