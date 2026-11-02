"""Orientation metrics of the pile solutions: `strip.evaluate` strict_neighbor_acc and flip_accuracy,
and the same two after each chain is turned as a whole to its majority-upright reading.

    uv run python model1_reassembly/audit/orientation.py \
        --pile normal data/sr_pile_normal_v2 model1_reassembly/results/pile_solutions/pile_normal_v2_solution.json.gz \
        --pile sideways data/sr_pile_sideways model1_reassembly/results/pile_solutions/pile_sideways_solution.json.gz \
        --pile mixed data/sr_pile_mixed_v2 model1_reassembly/results/pile_solutions/pile_mixed_v2_normal_solution.json.gz \
                    model1_reassembly/results/pile_solutions/pile_mixed_v2_sideways_solution.json.gz \
        --out model1_reassembly/results/pile_orientation.json

The solver reads a chain either way round: a chain and the same chain turned 180 degrees (reversed,
every strip flipped) have the same joins and the same score. Which of the two readings is upright
is not decided, so about half the chains come out upside down. Turning a chain uses the ground
truth and is an upper bound for a page-orientation step, not something the pipeline does."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from strip.contract import GroundTruth, Solution
from strip.evaluate import evaluate


def load(path: Path) -> dict:
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def merged(sols: list[Path]) -> Solution:
    chains, flipped, joins = [], [], []
    for f in sols:
        d = load(f)
        chains += d["chains"]
        flipped += d.get("flipped", [])
        joins += [tuple(j) for j in d.get("joins", [])]
    return Solution(chains=chains, flipped=flipped, joins=joins)


def turned(gt: GroundTruth, sol: Solution) -> tuple[Solution, int]:
    """Each chain read the way that puts most of its strips upright."""
    flipped = set(sol.flipped)
    chains, out_flipped, n_turned = [], set(), 0
    for c in sol.chains:
        wrong = sum((p in flipped) != gt.pieces[p].flipped for p in c)
        if 2 * wrong > len(c):
            n_turned += 1
            chains.append(c[::-1])
            out_flipped |= {p for p in c if p not in flipped}
        else:
            chains.append(c)
            out_flipped |= {p for p in c if p in flipped}
    return Solution(chains=chains, flipped=sorted(out_flipped), joins=sol.joins), n_turned


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pile", nargs="+", action="append", required=True, metavar="ARG",
                    help="name, pile folder, one or more solution files")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = {}
    for name, pile, *sols in a.pile:
        gt = GroundTruth.load(Path(pile) / "ground_truth.json")
        sol = merged([Path(s) for s in sols])
        ev = evaluate(gt, sol)
        sol2, n_turned = turned(gt, sol)
        ev2 = evaluate(gt, sol2)
        multi = [c for c in sol.chains if len(c) > 1]
        r = out[name] = {
            "pile": Path(pile).name, "solutions": [Path(s).name for s in sols],
            "pieces": len(gt.pieces),
            "pieces_entered_flipped": sum(t.flipped for t in gt.pieces.values()) / len(gt.pieces),
            "chains": len(sol.chains), "chains_len_gt1": len(multi),
            "chains_upside_down": n_turned,
            "neighbor_accuracy": ev["neighbor_accuracy"],
            "strict_neighbor_acc": ev["strict_neighbor_acc"],
            "flip_accuracy": ev["flip_accuracy"],
            "strict_neighbor_acc_chain_turned": ev2["strict_neighbor_acc"],
            "flip_accuracy_chain_turned": ev2["flip_accuracy"],
        }
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                                if k != "solutions"}))
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
