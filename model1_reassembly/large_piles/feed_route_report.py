"""Feed routing of whole piles by a feed detector, as solve_pile.py routes them; no solving.

    uv run python model1_reassembly/large_piles/feed_route_report.py <out.json> <feed_net.pt> <pile> [<pile> ...] [--cache-dir DIR]

Per pile (each with feed_truth.json): the pile decision (solve_pile.route), the share of inked
strips the detector calls sideways, and the strips routed to the wrong feed's pipeline
(inked, and all). Used on the dev piles to compare models/feed_net.pt with feed_net_r2.pt."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solve_pile import lengths, route  # noqa: E402

from strip.feed_net import FeedNet, _dev, dataset_windows, strip_logodds  # noqa: E402
from strip.weights import torch_load  # noqa: E402


def main() -> None:
    cache = None
    if "--cache-dir" in sys.argv:
        k = sys.argv.index("--cache-dir")
        cache = Path(sys.argv[k + 1])
        del sys.argv[k:k + 2]
    out, model, piles = Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
    net = FeedNet().to(_dev())
    net.load_state_dict(torch_load(model, map_location=_dev())["state"])
    res = json.loads(out.read_text()) if out.exists() else {}
    for pile in piles:
        ids, X, owner = dataset_windows(str(pile), cache)
        lo = strip_logodds(len(ids), X, owner, net)
        dec, side, _ = route(ids, lo, lambda some: lengths(pile, some))
        truth = json.loads((pile / "feed_truth.json").read_text())
        inked = np.isfinite(lo)
        wrong = np.array([(i in side) != (truth[i] == "sideways") for i in ids])
        res.setdefault(str(model), {})[pile.name] = {
            **dec, "truth_sideways_share": round(float(np.mean([truth[i] == "sideways" for i in ids])), 4),
            "called_sideways_inked": round(float((lo[inked] > 0).mean()), 4),
            "misrouted_inked": int(wrong[inked].sum()), "misrouted_all": int(wrong.sum()), "strips": len(ids)}
        print(pile.name, json.dumps(res[str(model)][pile.name]), flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
