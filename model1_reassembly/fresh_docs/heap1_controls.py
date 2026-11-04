"""Heap 1 of the fresh blind test holds one very large sheet cut into ~300 strips four times the usual
length. Diagnostic runs after the test (not part of it), each compared with the blind run of the same heap
on exactly the same strips: those present in the diagnostic input, minus the large sheet's.

    uv run python model1_reassembly/fresh_docs/heap1_controls.py data/sr_fresh data/sr_fresh_diag \
        model1_reassembly/results/fresh_docs_heap1_controls.json

  MOneNoTall    m1/heap1 without the strips over 1.5x the median length (chosen from image size alone)
  HighNoTall    high/heap1, the same
  MOneRand      m1/heap1 without 303 random strips of normal length (seed 7): the size control
  HighRand      high/heap1, the same
  MOneRandZero  m1/heap0 (no long strips) without 303 random strips: the size control on a heap without them
Diagnostic inputs: <diag>/input/<name>/<heap>, outputs <diag>/model1/<name>/<heap> (m1 no-tall: name m1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

RUNS = {"MOneNoTall": ("m1", "m1", "heap1"), "HighNoTall": ("high_notall", "high", "heap1"),
        "MOneRand": ("m1_rand", "m1", "heap1"), "HighRand": ("high_rand", "high", "heap1"),
        "MOneRandZero": ("m1_rand", "m1", "heap0")}


def joins(d: Path, heap: str) -> list:
    out = []
    for f in sorted(d.glob(f"{heap}_*_solution.json")):
        out += [(a, b) for a, b, _ in json.loads(f.read_text())["joins"]]
    return out


def score(J: list, truth: list, E: set) -> tuple[float, float, int]:
    good = set(truth) | {(b, a) for a, b in truth}
    J = [(a, b) for a, b in J if a in E and b in E]
    found = set(J) | {(b, a) for a, b in J}
    return sum(j in good for j in J) / len(J), sum(t in found for t in truth) / len(truth), len(J)


def evaluate(root: Path, diag: Path, key: str) -> dict | None:
    """The control's scores against the blind run on the same strips, or None if it has not run."""
    name, s, h = RUNS[key]
    d = diag / "model1" / name / h
    if not (d / "result.json").exists():
        return None
    g = json.loads((root / "answers" / s / h / "ground_truth.json").read_text())
    tall = {p["page_id"] for p in g["pages"].values() if p["height_px"] > 5000}
    kept = {e["id"] for e in json.loads((diag / "input" / name / h / "manifest.json").read_text())["pieces"]}
    E = {p for p in kept if g["pieces"][p]["page_id"] not in tall}
    # a kept strip whose page neighbour was removed has no true partner on that side and the solver
    # must join it to something: leave such strips out, or random removal looks like a precision loss
    for page in g["pages"].values():
        ids = [x for x in page["strip_ids"] if x is not None]
        for a, b in zip(ids, ids[1:]):
            if (a in kept) != (b in kept):
                E.discard(a), E.discard(b)
    truth = []
    for page in g["pages"].values():
        ids = [x for x in page["strip_ids"] if x is not None]
        truth += [(a, b) for a, b in zip(ids, ids[1:]) if a in E and b in E]
    bp, bf, bn = score(joins(root / "model1" / s / h, h), truth, E)
    p, f, n = score(joins(d, h), truth, E)
    return {"setting": s, "heap": h, "strips_evaluated": len(E), "true_joins": len(truth),
            "base_precision": bp, "precision": p, "base_found": bf, "found": f, "base_joins": bn, "joins": n}


def main():
    root, diag, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    res = {}
    for key in RUNS:
        r = evaluate(root, diag, key)
        if r is None:
            print("not run:", key)
            continue
        res[key] = r
        print(key, f"precision {100 * r['base_precision']:.1f} -> {100 * r['precision']:.1f}, "
              f"found {100 * r['base_found']:.1f} -> {100 * r['found']:.1f}", flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
