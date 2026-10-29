"""ncc and ncc_words for every ordered pair of as-scanned pieces (no flips in D1-D3)."""
import sys, time
from pathlib import Path
import numpy as np
from strip.contract import load_manifest
from strip.features import PairFeaturizer, _best_cosine
from strip.pieces import load_dataset

def main():
  for ds in sys.argv[1:]:
      t = time.time()
      m = load_manifest(Path(ds))
      pieces = load_dataset(Path(ds), m, workers=6)
      t1 = time.time()
      pf = PairFeaturizer(pieces)
      n = pf.n
      ncc = np.empty((n, n), np.float32); words = np.empty((n, n), np.float32)
      for s in range(0, n, 256):
          rows = np.arange(s, min(n, s + 256))
          ncc[rows], _ = _best_cosine(pf.bot[rows], pf.top)
          words[rows], _ = _best_cosine(pf.wbot[rows], pf.wtop)
      name = Path(ds).name
      np.savez_compressed(f"runs/global_solve/feat_{name}.npz", ids=np.array([p.id for p in pieces]),
                          ncc=ncc, ncc_words=words)
      print(name, n, f"load {t1-t:.0f}s features {time.time()-t1:.0f}s", flush=True)

if __name__ == '__main__':
    main()