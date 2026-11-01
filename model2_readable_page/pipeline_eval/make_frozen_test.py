"""Frozen Stage 2 test set: simulated shreds of the untouched test PDFs.

Same simulator settings as make_kill_set.py (sr_test_4mm conditions, post-test knobs
neutralised, blank strips kept, at most 2 pages per document), but from
data/sr_gov_pdfs/test, which no Stage 2 model or setting has been trained or tuned on.
Generated once, before any further tuning (30 Oct 2026); evaluated once, at the end.
The SHA-256 of ground_truth.json is written to frozen.json as a commitment.

usage (from repo root):  uv run python model2_readable_page/pipeline_eval/make_frozen_test.py
"""
import hashlib
import json
from dataclasses import fields
from pathlib import Path

from strip.shredder import Params, shred

OUT = Path("runs/stage2/frozen_test")


def main() -> None:
    assert not OUT.exists(), "frozen test set already exists: never regenerate it"
    test = json.loads(Path("runs/deep/sr_test_4mm/generator_params.json").read_text())
    names = {f.name for f in fields(Params)}
    p = Params(**{k: v for k, v in test.items() if k in names})
    for k, v in dict(fray_var=0.0, edge_var=0.0, edge_yellow=0.0, white_gain=1.0, paper_tint=1.0,
                     drop_blank=False, max_pages_per_doc=2).items():
        setattr(p, k, v)
    p.seed = 303
    pdfs = sorted(Path("data/sr_gov_pdfs/test").glob("*.pdf"))
    gt = shred(pdfs, OUT, p, 4, "none")
    h = hashlib.sha256((OUT / "ground_truth.json").read_bytes()).hexdigest()
    (OUT / "frozen.json").write_text(json.dumps({"created": "2026-10-30", "pdfs": len(pdfs), "pieces": len(gt.pieces),
                                                 "ground_truth_sha256": h}, indent=1))
    print(f"{len(pdfs)} PDFs -> {len(gt.pieces)} pieces in {OUT}; ground truth sha256 {h[:16]}...")


if __name__ == "__main__":
    main()
