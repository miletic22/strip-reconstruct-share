"""Reference solutions that bracket every real solver.

  oracle   ground-truth order: must score 1.0 on everything, or the harness is wrong
  random   random order in one chain: the floor a solver has to beat
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from .contract import GroundTruth, Solution, load_manifest


def oracle(gt: GroundTruth) -> Solution:
    chains = [[p for p in page.strip_ids if p is not None] for page in gt.pages.values()]
    return Solution(chains=[c for c in chains if c],
                    flipped=[pid for pid, t in gt.pieces.items() if t.flipped])


def random_order(piece_ids: list[str], seed: int = 0) -> Solution:
    ids = sorted(piece_ids)
    random.Random(seed).shuffle(ids)
    return Solution(chains=[ids])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kind", choices=["oracle", "random"])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.kind == "oracle":
        sol = oracle(GroundTruth.load(args.dataset / "ground_truth.json"))
    else:
        sol = random_order([p["id"] for p in load_manifest(args.dataset)["pieces"]], args.seed)
    sol.save(args.out)


if __name__ == "__main__":
    main()
