"""Review share to find every wrong join (100% join precision) next to the 99.9% share,
margin order, from the joins saved by review_queue.py. At these set sizes the 99.9%
target leaves floor(0.001 N) wrong joins unchecked, so each share is set by the rank of
one of the last few wrong joins.

    uv run python model1_reassembly/solver_studies/review_complete.py"""
import json
import os

import numpy as np

from strip.global_solve import review_budget, review_order

TAG = os.environ.get("RESULT_TAG", "")                  # r2: "_r2", as review_queue.py
res = {}
for s in ["s_cdip", "s_marques", "s_isri_ocr", "sr_test_4mm"]:
    if not os.path.exists(f"runs/global_solve/review{TAG}_{s}.npz"):
        continue
    z = np.load(f"runs/global_solve/review{TAG}_{s}.npz")
    ok = z["ok"].astype(bool)
    o = review_order(z["margin"], z["margin"], "margin")
    res[s] = {"joins": int(len(ok)), "wrong": int((~ok).sum()), "left_unchecked_at_999": int(0.001 * len(ok)),
              "review_999": round(review_budget(o, ok, 0.999), 4), "review_100": round(review_budget(o, ok, 1.0), 4)}
json.dump(res, open(f"runs/global_solve/review_complete{TAG}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
