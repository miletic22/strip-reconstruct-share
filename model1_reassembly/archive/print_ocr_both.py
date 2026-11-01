import sys
from strip.contract import GroundTruth, load_manifest
from strip.ocr import read_pieces
from strip.pieces import load_dataset
if __name__ == "__main__":
    ds = sys.argv[1]
    gt = GroundTruth.load(f"{ds}/ground_truth.json")
    ps = load_dataset(ds, load_manifest(ds), 4)
    tx = read_pieces(ps[:10], 4)
    for p, (a, b) in zip(ps[:10], tx):
        t = gt.pieces[p.id]
        print(t.doc_id[-3:], t.strip_index, "flip" if t.flipped else "up  ", "| scanned:", repr(a.text[:60]), "| rotated:", repr(b.text[:60]))
