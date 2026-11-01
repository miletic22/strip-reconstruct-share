import sys, time
import numpy as np
from strip.contract import GroundTruth, load_manifest
from strip.ocr import read_pieces
from strip.pieces import load_dataset

if __name__ == "__main__":
    ds = sys.argv[1]
    gt = GroundTruth.load(f"{ds}/ground_truth.json")
    ps = load_dataset(ds, load_manifest(ds), 12)
    t = time.time(); texts = read_pieces(ps, 12); print(f"OCR {len(ps)} pieces x2 in {time.time()-t:.1f}s")
    truth = np.array([gt.pieces[p.id].flipped for p in ps])
    r0 = np.array([a.readability for a, b in texts]); r1 = np.array([b.readability for a, b in texts])
    decided = np.abs(r0 - r1) > 1
    pred = r1 > r0
    print(f"OCR orientation: decided {decided.mean():.2f}, accuracy when decided {(pred == truth)[decided].mean():.3f}")
    heur = np.array([p.orient_score < 0 for p in ps])
    print(f"glyph heuristic accuracy on same pieces {(heur == truth)[decided].mean():.3f}")
    n_lines = [len((b if f else a).lines) for (a, b), f in zip(texts, truth)]
    print("complete lines per piece (upright):", np.bincount(n_lines))
    for (a, b), f, p in list(zip(texts, truth, ps))[3:7]:
        print(gt.pieces[p.id].page_id, (b if f else a).lines)
