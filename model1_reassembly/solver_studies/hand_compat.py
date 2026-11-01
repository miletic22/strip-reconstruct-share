"""Hand-crafted compatibility -> log-odds: logistic regression on (ncc, ncc_words).

Protocol (docs/evaluation_protocol.md): fitted on D3 (development) only. D1 and
D2 (test) use the D3 fit; D3 itself is cross-fitted over two halves of its pages
so no D3 pair is scored by a map that saw its label. (Before 28 Oct the fits were
D1 <- D2, D2 <- D1, D3 <- D1+D2, which used test labels.)"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from strip.contract import GroundTruth
from strip.evaluate import true_pairs
from strip.global_solve import Compat, compat_top1

D = {"s_marques": "data/s_marques", "s_isri_ocr": "data/s_isri_ocr", "s_cdip": "data/s_cdip"}

def load(name):
    z = np.load(f"runs/global_solve/feat_{name}.npz")
    ids = [str(x) for x in z["ids"]]
    gt = GroundTruth.load(f"{D[name]}/ground_truth.json")
    pos = {p: k for k, p in enumerate(ids)}
    y = np.zeros((len(ids), len(ids)), bool)
    for a, b in true_pairs(gt):
        y[pos[a], pos[b]] = True
    X = np.stack([z["ncc"], z["ncc_words"]], -1)
    return ids, X, y, gt

data = {k: load(k) for k in D}
out = {}
ids3, X3, y3, gt3 = data["s_cdip"]
page3 = np.array([gt3.pieces[p].page_id for p in ids3])
pages3 = sorted(set(page3))
half = np.isin(page3, pages3[::2])                       # fold A: every other page

def fit(mask_rows):
    sel = mask_rows[:, None] & mask_rows[None, :]
    return LogisticRegression(C=1.0, max_iter=1000).fit(X3[sel], y3[sel])

full = fit(np.ones(len(ids3), bool))
fa, fb = fit(half), fit(~half)
for name in ["s_marques", "s_isri_ocr", "s_cdip"]:
    ids, X, y, gt = data[name]
    if name == "s_cdip":       # cross-fit: rows of fold A scored by the map fitted on fold B
        La = fb.decision_function(X.reshape(-1, 2)).reshape(len(ids), len(ids))
        Lb = fa.decision_function(X.reshape(-1, 2)).reshape(len(ids), len(ids))
        L = np.where(half[:, None], La, Lb).astype(np.float32)
        lr = full
    else:
        lr = full
        L = lr.decision_function(X.reshape(-1, 2)).reshape(len(ids), len(ids)).astype(np.float32)
    np.fill_diagonal(L, -np.inf)
    np.savez_compressed(f"runs/global_solve/compat_hand_{name}.npz", ids=np.array(ids), L=L)
    c = Compat.from_dense(L)
    out[name] = {"coef": lr.coef_.tolist(), "intercept": float(lr.intercept_[0]), "fit_on": "D3",
                 "top1_all": compat_top1(c, gt, ids)}
    print(name, out[name])
json.dump(out, open("runs/global_solve/compat_hand_fit.json", "w"), indent=1)
