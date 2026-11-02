"""Re-run step 6 of a pile (`large_piles/run_pile.py`) with another LKH time limit per TSP solve.

    uv run python model1_reassembly/audit/time_limit.py <seconds> <run_pile.py arguments...>

run_pile.py fixes `time_limit=20` in its Settings; this wrapper replaces only that value and
counts how often the greedy safety net in `strip.global_solve.tsp_paths` beat the LKH tour.
The counts go to <out>_tsp.json next to run_pile's own outputs. run_pile.py itself is not changed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "large_piles"))

import run_pile  # noqa: E402

import strip.global_solve as gs  # noqa: E402


def main() -> None:
    limit = float(sys.argv[1])
    sys.argv = [run_pile.__file__, *sys.argv[2:]]
    out = Path(sys.argv[3])

    settings = run_pile.Settings
    run_pile.Settings = lambda **kw: settings(**{**kw, "time_limit": limit})

    # tsp_paths calls path_value_of twice, greedy path first, then the LKH path
    calls, value = [], gs.path_value_of

    def path_value_of(L, path):
        v = value(L, path)
        calls.append(v)
        return v

    gs.path_value_of = path_value_of
    stats = {"solves": 0, "greedy_won": 0, "seconds": [], "sizes": []}
    tsp = gs.tsp_paths

    def tsp_paths(L, *a, **k):
        t, n = time.time(), len(calls)
        r = tsp(L, *a, **k)
        if len(calls) == n + 2:
            stats["solves"] += 1
            stats["greedy_won"] += int(calls[n] > calls[n + 1] + 1e-6)
            stats["seconds"].append(round(time.time() - t, 2))
            stats["sizes"].append(len(L))
        return r

    gs.tsp_paths = tsp_paths
    t0 = time.time()
    run_pile.main()
    stats.update(time_limit=limit, wall_seconds=round(time.time() - t0, 1),
                 solves_at_limit=sum(s >= limit for s in stats["seconds"]))
    out.with_name(out.stem + "_tsp.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("seconds", "sizes")}))


if __name__ == "__main__":
    main()
