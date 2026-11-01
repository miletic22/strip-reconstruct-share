"""Torn strips prototype on synthetic segments (10 pages x 25 strips, A4 height):
tear evidence strength x share of strips torn, with ablations (no offsets,
no horizontal consensus, oracle columns)."""
import json, time
from strip.global_solve import solve_torn, synthetic_torn, torn_eval

rows = []
for p_torn in [0.3, 0.6]:
    for mu_v in [3.0, 1.5, 0.0]:
        d = synthetic_torn([25] * 10, p_torn=p_torn, mu_v=mu_v, seed=1)
        for name, kw in [("full", {}), ("no consensus", dict(consensus=False)),
                         ("no offsets", dict(use_offsets=False)), ("oracle columns", dict(oracle_columns=True))]:
            t = time.time()
            e = torn_eval(d, solve_torn(d, **kw))
            row = dict(p_torn=p_torn, mu_tear=mu_v, variant=name, s=time.time() - t,
                       **{k: float(v) for k, v in e.items()})
            rows.append(row)
            print(json.dumps(row), flush=True)
json.dump(rows, open("runs/global_solve/torn.json", "w"), indent=1)
