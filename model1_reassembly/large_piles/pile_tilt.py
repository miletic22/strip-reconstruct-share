"""Page-cue evidence for sideways piles: the text tilt (and toner) two strips share, added to
a shortlist compat file (strip.scale / pile_contour.py format).

    uv run python model1_reassembly/large_piles/pile_tilt.py fit   <dev_pile> <compat.npz> <sidesig.npz>
    uv run python model1_reassembly/large_piles/pile_tilt.py apply <pile> <compat.npz> <sidesig.npz> <out.npz>

Two strips that touch come from one page, and every strip of a page shows the page's feed
skew (model1_reassembly/sideways_feed/sideways_signatures.py), so a large tilt difference speaks
against a join. fit: a logistic regression (compat log-odds as a fixed offset) over the shortlisted candidate pairs of the dev
pile (data/sr_devpile_sideways, training-side pages only), label = true successor, on the
compat log-odds, the tilt difference in units of TILT_SD (clipped, squared, and whether both
tilts are known) and the toner difference; saved to runs/scale/pile_tilt_cal.json. apply:
the new log-odds = that logistic's logit, the shortlist re-sorted; nothing is fitted on the
pile it is applied to."""
import json
import sys
from pathlib import Path

import numpy as np

from strip.contract import GroundTruth

TILT_SD, CLIP = 0.003, 6.0
CAL = Path("runs/scale/pile_tilt_cal.json")


def pair_x(idx, val, F, pos_of_id):
    m, K = idx.shape
    piece = np.arange(m) // 2
    t = F[pos_of_id, 0]
    ton = F[pos_of_id, 2]
    i = np.repeat(np.arange(m), K)
    j = idx.ravel()
    ok = (j >= 0) & np.isfinite(val.ravel())
    ti, tj = t[piece[i]], t[piece[np.maximum(j, 0)]]
    known = np.isfinite(ti) & np.isfinite(tj)
    d = np.where(known, np.minimum(np.abs(ti - tj) / TILT_SD, CLIP), 0.0)
    dt = np.abs(ton[piece[i]] - ton[piece[np.maximum(j, 0)]])
    dt = np.where(np.isfinite(dt), np.minimum(dt / 0.05, CLIP), 0.0)
    X = np.stack([val.ravel(), d, d ** 2, known.astype(float), dt], 1)
    return X, i, j, ok


def fit_offset(X, y):
    """Logistic regression with the compat log-odds as a fixed offset (coefficient 1), so the
    scale the solver's break cost and margins were set on is kept; the other columns and an
    intercept are fitted. Returns (coef incl. the 1 for val, intercept, mean log-likelihood)."""
    from scipy.optimize import minimize
    off, Z = X[:, 0], np.column_stack([X[:, 1:], np.ones(len(X))])

    def f(w):
        t = off + Z @ w
        nll = np.logaddexp(0, t) - y * t
        g = Z.T @ (1 / (1 + np.exp(-t)) - y)
        return nll.mean(), g / len(y)
    w = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
    return [1.0] + w[:-1].tolist(), float(w[-1]), -float(f(w)[0])


def load(pile: Path, compat: Path, sig: Path):
    z = dict(np.load(compat))
    s = np.load(sig)
    sid = {str(x): k for k, x in enumerate(s["ids"])}
    ids = [str(x) for x in z["ids"]]
    return z, ids, s["F"], np.array([sid[p] for p in ids])


def main():
    mode, pile, compat, sig = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    z, ids, F, pos = load(pile, compat, sig)
    X, i, j, ok = pair_x(z["idx"], z["val"], F, pos)
    if mode == "fit":
        gt = GroundTruth.load(pile / "ground_truth.json")
        p_of = {p: k for k, p in enumerate(ids)}
        up = lambda p: 2 * p_of[p] + int(gt.pieces[p].flipped)
        good = set()
        for page in gt.pages.values():
            s = [x for x in page.strip_ids if x is not None]
            for a, b in zip(s, s[1:]):
                good.add((up(a), up(b)))
                good.add((up(b) ^ 1, up(a) ^ 1))
        y = np.array([(a, b) in good for a, b in zip(i[ok], j[ok])])
        coef, b0, ll1 = fit_offset(X[ok], y)
        _, _, ll0 = fit_offset(X[ok][:, :1], y)
        cal = {"coef": coef, "intercept": b0, "features": ["val", "d", "d2", "known", "toner"],
               "tilt_sd": TILT_SD, "fit_pile": str(pile), "n_pairs": int(ok.sum()), "n_pos": int(y.sum()),
               "loglik_with": ll1, "loglik_val_only": ll0}
        CAL.write_text(json.dumps(cal, indent=1))
        print(json.dumps(cal, indent=1))
        return
    cal = json.loads(CAL.read_text())
    new = np.full(len(i), -np.inf)
    new[ok] = X[ok] @ np.array(cal["coef"]) + cal["intercept"]
    m, K = z["idx"].shape
    new = new.reshape(m, K)
    o = np.argsort(-new, axis=1)
    idx = np.take_along_axis(z["idx"], o, 1)
    val = np.take_along_axis(new, o, 1).astype(np.float32)
    idx = np.where(np.isfinite(val), idx, -1)
    info = json.loads(str(z["info"])) if "info" in z else {}
    info["tilt"] = {"cal": str(CAL)}
    np.savez(sys.argv[5], **{**z, "idx": idx, "val": val, "info": np.array(json.dumps(info))})
    print(f"tilt evidence added for {m} views -> {sys.argv[5]}")


if __name__ == "__main__":
    main()
