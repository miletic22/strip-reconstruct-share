# Headline results and where each number comes from

Every number quoted in a README, model card or report should appear here, with the file
that holds it and the script that wrote it. If a document disagrees with the file, the
file wins: please open an issue.

**All Serbian results are on simulated shreds.** The 95% intervals cover the sampling of
pages or documents only, not how faithful the simulator is to a real shredder.

## Model 1: reassembly

*Filled in by the Model 1 session (see `model1_reassembly/MODEL_CARD.md`).*

## Model 2: readable page

### Frozen test: 25 documents, 59 pages, 4 mm, fully mixed; run once (1 Nov 2026)

Files: `model2_readable_page/results/final/<config>.json`, written by
`pipeline_eval/run_pipeline.py` and run by `pipeline_eval/run_final.sh`. Log:
`results/final/run_final.log`. The test set's ground-truth SHA-256 is in
`results/final/frozen_test_frozen.json`.

| Number | Value | File → field |
|---|---|---|
| Document word recall, full system | 0.706 (0.620–0.777) | `frozen_full.json` → `doc_recall_pooled` |
| Pile precision, full system | 0.729 | `frozen_full.json` → `pile_precision` |
| Standard OCR on Model 1's page | 0.224 (0.194–0.252) | `frozen_today.json` → `doc_recall_pooled` |
| Without word correction | 0.598 (0.514–0.672) | `frozen_nowords.json` |
| Without the gap filler | 0.693 (0.606–0.763) | `frozen_nofill.json` |
| True strip order | 0.773 (0.719–0.821) | `frozen_true.json` |
| 10k-strip pile, same 25 documents | 0.777 (0.736–0.810) | `pile10k_full.json` |
| Paired differences: word correction +0.103 (0.085–0.123); filler +0.011 (−0.001–0.025); true order +0.068 (0.012–0.133); full vs today +0.492 (0.407–0.572) | | per-document `doc_recall` in the five `frozen_*.json`, paired bootstrap over documents, seed 0 (§6.5 of `docs/readable_pdf_investigation.md`) |
| Without the 7 near-duplicate test pages (24 documents) | 0.706 (0.616–0.782) | recomputed in the cross-review from the same `texts.json`, which is not shipped (`docs/REVIEW.md` #3) |
| Recall by word kind, false-word rate (27 per 100 shown, 56% of them real words) | | `error_breakdown.json`, written by `pipeline_eval/error_breakdown.py` |

### Gap filler on real shreds (D2: 19 English pages, a real strip-cut shredder; 5-fold CV)

| Number | Value | File / script |
|---|---|---|
| Red ink that is real ink, adapted filler | 0.830 (0.773–0.897) | `results/d2/fill_cv_d2.log`, pooled by `gap_filler/pool_d2_cv.py` |
| Lost ink restored, adapted filler | 0.668 (0.610–0.757) | same |
| Same, simulation-only filler | 0.764 (0.713–0.823); 0.165 (0.137–0.206) | same |
| Tesseract word recall, A4 + filler vs Model 1's page | +3.8 points (+1.9 to +5.6), better on 14/19 pages | `results/d2/eval_d2_cv.json` (`recall`), paired bootstrap over pages, seed 0 |

The report (`docs/readable_pdf_investigation.md` §6.4) gives intervals that differ from
these in the third decimal (e.g. 0.774–0.897): an earlier bootstrap with another
resampling order. The point estimates are identical.

### Gap filler on simulated dev pages (23 pages)

| Number | Value | File |
|---|---|---|
| `fill_v3`: red-ink precision 0.904 (0.845–0.938), lost-ink recall 0.777 (0.722–0.826) | | `results/sim_dev/fill_v3_simdev.log` |
| `fill_v2`: red-ink precision 0.923, lost-ink recall 0.770 | | `results/sim_dev/fill_v2_simdev.log` |

### Development-set numbers

The numbers on the 29-page dev set (`kill_dev`), used to choose settings, are in
`docs/readable_pdf_investigation.md` §6.1–6.4. Their run outputs are not shipped; rerun the
scripts named there on `stage2_kill_dev` to reproduce them.
