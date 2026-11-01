import sys, time
from pathlib import Path
from strip.contract import load_manifest
from strip.features import make_views, pair_features
from strip.ocr import read_pieces
from strip.pieces import load_dataset

if __name__ == "__main__":
    ds = Path(sys.argv[1]); t = time.time()
    ps = load_dataset(ds, load_manifest(ds), 12); print("load", round(time.time() - t, 1), flush=True); t = time.time()
    vs = make_views(ps); print("views", round(time.time() - t, 1), flush=True); t = time.time()
    F = pair_features(vs); print("features", round(time.time() - t, 1), F.shape, flush=True); t = time.time()
    tx = read_pieces(ps, 12); print("ocr", round(time.time() - t, 1), flush=True)
