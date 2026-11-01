# Evaluation protocol

Fixed on 28 October 2026, after the research review (docs/research_review.md).
Changing it later must be recorded here, with the reason.

## Roles of the real benchmarks
| Set | Role | Allowed uses |
|---|---|---|
| D3 (S-CDIP) | development | simulator calibration, temperatures, thresholds, any tuning |
| D1 (S-MARQUES) | held-out test | final numbers only; no decision may look at it |
| D2 (S-ISRI-OCR) | secondary test | final numbers only; its shredder model also appears in D3, so report that |

Earlier choices that looked at D2 (posterior temperature 0.7, hand-crafted
score fits) are re-done on D3. Numbers computed before this date on D1/D2 from
untuned checkpoints (e.g. EdgeNet step ~3,800: D1 96.57 ± 3.94, D2 96.91 ± 6.69)
are recorded as such and replaced by the frozen-model results.

## Serbian sets
- Training uses data/sr_gov_pdfs/train only. data/sr_gov_pdfs/test (59 pages,
  frozen) is the test. 7 test pages are near-duplicate templates of train pages,
  and every test publisher also appears in train: results are reported on all 59
  pages and on the 52 pages without near-duplicates.
- All Serbian shreds are simulated. Every table says so. The realism check
  (model1_reassembly/single_page/calibrate_shredder.py, real-vs-simulated AUC) is reported next to them.

## Model selection
- Checkpoints are chosen on synthetic validation pages only.
- At least 3 training seeds; report mean and spread.

## Review-queue rule (amended 28 October 2026, before measuring)
Real use is evidentiary, so the primary target is **99.9% join precision**
after review; 99% is secondary and only breaks ties. The ordering rule
(MCMC only, margin only, MCMC with margin tie-break, rank average) is
chosen by the smallest review share at 99.9% on a development pool of
D3 plus a Serbian development set: simulated shreds, with a fresh simulator
seed, of Serbian pages from the training side of the split. Never the frozen
test pages, and not D1/D2. Reason for the change: D3 alone has a much weaker
model than real use (top-1 0.85 vs 0.92–0.98), so its confidence values
do not saturate; the rules differ mainly when they do. The earlier choice
(rank average, selected on D3 at 99%) is reported as well, for transparency.

## Reporting
- Single-page protocol (src/strip/benchmark.py: mean ± sd over pages, strips
  upright), as in Paixão et al., and mixed-pile neighbour accuracy.
- Orientation given and orientation estimated (D1–D3 with real strips turned
  180° at random) are reported separately.
- 95% bootstrap CIs over pages; paired per-page tests against published results.
- Calibration: ECE and reliability on D1/D2 with calibration fitted on synthetic
  plus D3; the review budget needed for 99% and 99.9% join precision.
- Clean and damaged conditions are reported separately (model1_reassembly/docs/damage_model.md).
