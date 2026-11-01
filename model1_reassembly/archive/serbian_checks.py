import sys
import numpy as np
from strip.contract import GroundTruth, load_manifest
from strip.ocr import read_pieces
from strip.pieces import load_dataset

if __name__ == "__main__":
    ds = sys.argv[1]
    gt = GroundTruth.load(f"{ds}/ground_truth.json")
    ps = load_dataset(ds, load_manifest(ds), 8)
    texts = read_pieces(ps, 8)
    for script in ["cyr", "lat"]:
        sel = [k for k, p in enumerate(ps) if script in gt.pieces[p.id].doc_id]
        truth = np.array([gt.pieces[ps[k].id].flipped for k in sel])
        glyph = np.array([ps[k].orient_score < 0 for k in sel])
        r0 = np.array([texts[k][0].readability for k in sel]); r1 = np.array([texts[k][1].readability for k in sel])
        ocr = r1 > r0
        print(f"{script}: n={len(sel)} flipped={truth.sum()}  glyph-heuristic acc={np.mean(glyph == truth):.2f}  OCR-readability acc={np.mean(ocr == truth):.2f}")
        k = next(k for k in sel if texts[k][int(truth[sel.index(k)])].lines)
        print("   sample OCR lines:", texts[k][int(gt.pieces[ps[k].id].flipped)].lines[:2])
    from strip.lm import LineScorer
    lm = LineScorer()
    f0 = lm.fluency([a.text for a, b in texts]); f1 = lm.fluency([b.text for a, b in texts])
    truth = np.array([gt.pieces[p.id].flipped for p in ps])
    ok = ~np.isnan(f0) & ~np.isnan(f1)
    print(f"LM fluency orientation: decided {ok.mean():.2f}, accuracy {np.mean((f1 > f0)[ok] == truth[ok]):.3f}, "
          f"median margin {np.median(np.abs(f0 - f1)[ok]):.2f} nats/char")
    g0, g1 = np.nan_to_num(f0, nan=-9.0), np.nan_to_num(f1, nan=-9.0)
    dec = (g0 != g1)
    print(f"LM fluency, empty read = worst: decided {dec.mean():.2f}, accuracy {np.mean((g1 > g0)[dec] == truth[dec]):.3f}")
    for name in ["cyr", "lat"]:
        sel = np.array([name in gt.pieces[p.id].doc_id for p in ps]) & dec
        print(f"   {name}: decided {sel.sum()}, accuracy {np.mean((g1 > g0)[sel] == truth[sel]):.3f}")
