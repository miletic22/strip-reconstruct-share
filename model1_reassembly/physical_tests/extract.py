"""Per-piece physical features (contours, thickness, ink layout) for every set, cached.

    uv run python model1_reassembly/physical_tests/extract.py [set ...]
"""
import sys
import time

from common import SETS, feats

if __name__ == "__main__":
    done = set()
    for name in sys.argv[1:] or SETS:
        ds = SETS[name][0]
        if ds in done:
            continue
        done.add(ds)
        t = time.time()
        f = feats(name)
        print(name, len(f["ids"]), f"{time.time() - t:.0f}s", flush=True)
