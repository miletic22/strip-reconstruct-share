"""Collect the time-limit re-runs of a pile (audit/time_limit.py) into one file, with the
pile_ci.py intervals of each solution and how much each solution differs from the frozen one.

    uv run python model1_reassembly/audit/time_limit_summary.py data/sr_pile_sideways \
        frozen=runs/scale/sr_pile_sideways_frozen4.json 20=<dir>/side_t20.json 5=<dir>/side_t5.json \
        60=<dir>/side_t60.json --out model1_reassembly/results/pile_time_limit.json

Each name=path is a run_pile.py output; its solution is <stem>_solution.json and, for the re-runs,
its TSP counts <stem>_tsp.json. The first one is the reference for the differences."""

import json
import subprocess
import sys
from pathlib import Path

CI = Path(__file__).resolve().parents[1] / "large_piles" / "pile_ci.py"
KEYS = ["true_joins_recovered", "join_precision", "review_999", "strict", "page_ari", "chains_per_page",
        "n_joins"]


def joins(sol: Path) -> set:
    return {(a, b) for a, b, _ in json.loads(sol.read_text())["joins"]}


def main() -> None:
    args = [a for a in sys.argv[1:] if "=" in a]
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    pile = Path(sys.argv[1])
    res, ref = {"pile": pile.name, "runs": {}}, None
    for name, path in (a.split("=", 1) for a in args):
        p = Path(path)
        sol = p.with_name(p.stem + "_solution.json")
        r = json.loads(p.read_text())
        ci = json.loads(subprocess.run([sys.executable, str(CI), str(pile), str(sol)], check=True,
                                       capture_output=True, text=True).stdout)
        row = {"run_pile": {k: r[k] for k in KEYS}, "solve_seconds": r["timing"]["solve"], "pile_ci": ci}
        tsp = p.with_name(p.stem + "_tsp.json")
        if tsp.exists():
            row["tsp"] = {k: v for k, v in json.loads(tsp.read_text()).items() if k != "sizes"}
        J = joins(sol)
        if ref is None:
            ref = J
        row["joins_not_in_first"] = len(J - ref)
        res["runs"][name] = row
        print(name, json.dumps({"found": ci["joins_found"], "right": ci["precision"], "review_999": ci["review_999"],
                                "strict": round(r["strict"], 4), "solve_s": r["timing"]["solve"],
                                "differs_from_first": row["joins_not_in_first"],
                                **({"greedy_won": row["tsp"]["greedy_won"], "solves": row["tsp"]["solves"]}
                                   if "tsp" in row else {})}))
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
