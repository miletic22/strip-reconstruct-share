"""Serbian development set for the review-rule choice (docs/evaluation_protocol.md).

Pages: the EdgeNet validation documents of data/sr_gov_pdfs/train (sha1(doc) % 1000
/ 1000 < 0.12, as in strip.deep.train.PageStore), never the frozen test pages.
Simulator: exactly runs/deep/sr_test_4mm/generator_params.json (deployment-like
test conditions) with only the seed changed. Knobs added to the simulator after
the test sets were made are set to the value that reproduces the old behaviour
(no effect): fray_var 0, edge_var 0, edge_yellow 0, white_gain 1, paper_tint 1;
damage none. usage: make_sr_dev.py [seed] [out]"""
import hashlib, json, sys
from dataclasses import fields
from pathlib import Path
from strip.shredder import Params, shred

def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 101
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("runs/deep/sr_dev_4mm")
    test = json.loads(Path("runs/deep/sr_test_4mm/generator_params.json").read_text())
    names = {f.name for f in fields(Params)}
    p = Params(**{k: v for k, v in test.items() if k in names})
    for k, v in dict(fray_var=0.0, edge_var=0.0, edge_yellow=0.0, white_gain=1.0, paper_tint=1.0).items():
        setattr(p, k, v)
    p.seed = seed
    pdfs = [f for f in sorted(Path("data/sr_gov_pdfs/train").glob("*.pdf"))
            if int(hashlib.sha1(f.name.rsplit("_p", 1)[0].encode()).hexdigest(), 16) % 1000 / 1000 < 0.12]
    gt = shred(pdfs, out, p, 4, "none")
    print(f"{len(pdfs)} PDFs -> {len(gt.pieces)} pieces ({len(gt.missing)} missing) in {out}, seed {seed}")


if __name__ == "__main__":
    main()
