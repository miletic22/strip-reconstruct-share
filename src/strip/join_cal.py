"""Probability that a pile join is right, from the solver's margin confidence.

`join_confidence(kind="margin")` gives sigmoid(margin): the join's log-odds over the best
alternative successor or predecessor. That ranks joins well, but it is not a probability.
On the dev piles a join it scores below 0.1 is right about 9 times in 10. This module maps the
margin through a Platt fit, p = sigmoid(a * margin + b), with one fit per feed, each fitted on
that feed's dev pile (`model1_reassembly/large_piles/join_cal.py fit`). The map is strictly
increasing, so the review order stays the same.

A calibration file is JSON: {"kind": "margin_platt", "a": ..., "b": ..., "fit_on": ..., ...}."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

KIND = "margin_platt"


def margin(conf: np.ndarray) -> np.ndarray:
    """Back from sigmoid(margin) to the margin (a confidence of exactly 0 or 1 is clipped)."""
    c = np.clip(np.asarray(conf, np.float64), 1e-300, 1 - 1e-16)
    return np.log(c) - np.log1p(-c)


def fit(conf: np.ndarray, correct: np.ndarray) -> dict:
    """Platt fit of join correctness on the margin, by maximum likelihood."""
    m, y = margin(conf), np.asarray(correct, np.float64)

    def nll(w):
        z = w[0] * m + w[1]
        return np.sum(y * np.logaddexp(0, -z) + (1 - y) * np.logaddexp(0, z))

    a, b = minimize(nll, [1.0, 0.0], method="BFGS").x
    if a <= 0:
        raise ValueError(f"Platt slope {a:.3g} is not positive: the margin does not rank these joins")
    return {"kind": KIND, "a": float(a), "b": float(b), "n_joins": int(len(y)), "n_wrong": int(len(y) - y.sum())}


def load(path: Path) -> dict:
    cal = json.loads(Path(path).read_text())
    if cal.get("kind") != KIND:
        raise ValueError(f"{path}: not a {KIND} calibration")
    return cal


def apply(cal: dict, conf: np.ndarray) -> np.ndarray:
    z = cal["a"] * margin(conf) + cal["b"]
    return 1 / (1 + np.exp(-z))
