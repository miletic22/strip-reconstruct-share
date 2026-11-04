"""Fit and check the pile join calibration (strip.join_cal) from solved piles; no re-solving.

  join_cal.py fit <pile> <solution.json> <out_cal.json>
      Platt fit of join correctness on the margin. Fit on a dev pile only.
  join_cal.py fit-many <out_cal.json> <pile> <solution.json> [<pile> <solution.json> ...]
      The same fit pooled over several dev solutions (e.g. one feed's parts of every dev pile).
  join_cal.py report <pile> <solution.json>[,<solution.json>...] [<cal.json>[,<cal.json>...]]
      Reliability table (10 equal-width bins), ECE, Brier score and log loss of the joins in the
      solutions, pooled. With calibration files (one per solution, in the same order), the
      solutions' margin confidences are mapped through them first; a solution already written
      with a calibration is reported as it is.

A join is right if it is a true contact read either way round (a page turned as a whole), as
in run_pile.py."""
import json
import sys
from pathlib import Path

import numpy as np

from strip import join_cal


def labelled(pile: Path, sol_path: Path) -> tuple[np.ndarray, np.ndarray]:
    g = json.loads((pile / "ground_truth.json").read_text())
    P, good = g["pieces"], set()
    for page in g["pages"].values():
        s = [x for x in page["strip_ids"] if x is not None]
        for a, b in zip(s, s[1:]):
            fa, fb = bool(P[a]["flipped"]), bool(P[b]["flipped"])
            good |= {((a, fa), (b, fb)), ((b, not fb), (a, not fa))}
    sol = json.loads(sol_path.read_text())
    fl = set(sol["flipped"])
    conf = np.array([c for *_, c in sol["joins"]], np.float64)
    ok = np.array([((a, a in fl), (b, b in fl)) in good for a, b, _ in sol["joins"]])
    return conf, ok


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    e = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for k, (lo, hi) in enumerate(zip(e[:-1], e[1:])):
        s = (p >= lo) & ((p < hi) if k < bins - 1 else (p <= hi))
        if s.any():
            ece += s.mean() * abs(p[s].mean() - y[s].mean())
            rows.append({"bin": [round(lo, 2), round(hi, 2)], "n": int(s.sum()), "wrong": int((~y[s]).sum()),
                         "mean_p": float(p[s].mean()), "right": float(y[s].mean())})
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return {"n": int(len(y)), "wrong": int((~y).sum()), "mean_p": float(p.mean()), "precision": float(y.mean()),
            "ece": float(ece), "brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(q) + (~y) * np.log(1 - q))), "bins": rows}


def main():
    if sys.argv[1] == "fit-many":
        # pooled over several dev solutions: fit-many <out_cal.json> <pile> <solution.json> [<pile> <solution.json> ...]
        rest = sys.argv[3:]
        items = [(Path(a), Path(b)) for a, b in zip(rest[::2], rest[1::2])]
        L = [labelled(pl, so) for pl, so in items]
        conf, ok = np.concatenate([c for c, _ in L]), np.concatenate([o for _, o in L])
        cal = {**join_cal.fit(conf, ok), "fit_on": [f"{pl}: {so}" for pl, so in items],
               "joins": int(len(ok)), "wrong": int((~ok).sum())}
        cal["dev_reliability"] = {f"{pl.name}: {so.name}": {k: v for k, v in reliability(join_cal.apply(cal, c), o).items()
                                                           if k != "bins"} for (pl, so), (c, o) in zip(items, L)}
        Path(sys.argv[2]).write_text(json.dumps(cal, indent=1) + "\n")
        print(json.dumps(cal, indent=1))
        return
    cmd, pile = sys.argv[1], Path(sys.argv[2])
    sols = [Path(s) for s in sys.argv[3].split(",")]
    if cmd == "fit":
        conf, ok = labelled(pile, sols[0])
        cal = {**join_cal.fit(conf, ok), "fit_on": f"{pile.name}: {sols[0].name}"}
        Path(sys.argv[4]).write_text(json.dumps(cal, indent=1) + "\n")
        print(json.dumps(cal, indent=1))
    elif cmd == "report":
        cals = [join_cal.load(Path(c)) for c in sys.argv[4].split(",")] if len(sys.argv) > 4 else [None] * len(sols)
        P, Y = [], []
        for s, cal in zip(sols, cals, strict=True):
            conf, ok = labelled(pile, s)
            P.append(conf if cal is None else join_cal.apply(cal, conf))
            Y.append(ok)
        print(json.dumps(reliability(np.concatenate(P), np.concatenate(Y)), indent=1))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
