"""Deployment-like Serbian pages for the Stage 2 kill test, with every strip kept.

Same pages and simulator settings as model1_reassembly/solver_studies/make_sr_dev.py (the
EdgeNet validation documents, runs/deep/sr_test_4mm conditions with the
post-test knobs neutralised), except: blank strips are kept (drop_blank off, so
every page is complete and wholly "intact"), at most 2 pages per document, a
new seed, and only the first --docs documents. shred_sr_train_a is not used
for this because it was made with training augmentation (ink_loss 0.9 vs 0.35,
noise 7 vs 2.5), which overstates cut damage.

usage (from repo root):
  uv run python model2_readable_page/pipeline_eval/make_kill_set.py --docs 40 --out runs/stage2/kill_dev
"""
import argparse
import hashlib
import json
from dataclasses import fields
from pathlib import Path

from strip.shredder import Params, shred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--out", default="runs/stage2/kill_dev")
    a = ap.parse_args()
    test = json.loads(Path("runs/deep/sr_test_4mm/generator_params.json").read_text())
    names = {f.name for f in fields(Params)}
    p = Params(**{k: v for k, v in test.items() if k in names})
    for k, v in dict(fray_var=0.0, edge_var=0.0, edge_yellow=0.0, white_gain=1.0, paper_tint=1.0,
                     drop_blank=False, max_pages_per_doc=2).items():
        setattr(p, k, v)
    p.seed = a.seed
    pdfs = [f for f in sorted(Path("data/sr_gov_pdfs/train").glob("*.pdf"))
            if int(hashlib.sha1(f.name.rsplit("_p", 1)[0].encode()).hexdigest(), 16) % 1000 / 1000 < 0.12]
    gt = shred(pdfs[:a.docs], Path(a.out), p, 4, "none")
    print(f"{len(pdfs[:a.docs])} PDFs -> {len(gt.pieces)} pieces ({len(gt.missing)} missing) in {a.out}")


if __name__ == "__main__":
    main()
