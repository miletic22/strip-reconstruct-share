# Headline results and where each number comes from

Every number quoted in a README, model card or report should appear here, with the file
that holds it and the script that wrote it. If a document disagrees with the file, the
file wins: please open an issue.

**All Serbian results are on simulated shreds.** The 95% intervals cover the sampling of
pages or documents only, not how faithful the simulator is to a real shredder.

## Model 1: strip reassembly

Every number below is printed by a script from the file named; the small result files are
copied into `model1_reassembly/results/`. Serbian results are on simulated shreds; real-shred
results are on third-party benchmarks. Intervals cover sampling of pages, documents or
training seeds only, not the simulator's fidelity to real shredders.

| Number | Value | File (`model1_reassembly/results/`) | Script |
|---|---|---|---|
| Single-page accuracy, S-MARQUES (real), 3 seeds | 97.8 ± 0.3% | `seeds_summary.json` → `sets.s_marques.across_seeds.single_tsp_mean` | `single_page/eval_seeds.py summary` |
| Single-page accuracy, S-ISRI-OCR (real), 3 seeds | 97.6 ± 0.6% | `seeds_summary.json` → `sets.s_isri_ocr…single_tsp_mean` | same |
| Calibration error (ECE), seed 0 | 1.8% S-MARQUES, 1.5% S-ISRI-OCR | `posterior_learned.json` (paper `numbers.tex`: `eceOne`, `eceTwo`) | `solver_studies/posterior_learned.py` |
| Review for 99.9% join precision, seed 0 | 41% S-MARQUES, 36% S-ISRI-OCR, 26% Serbian 4 mm | `review_complete.json` → `review_999` | `solver_studies/review_complete.py` |
| Sideways single page, test set C | 94.7% (93.7–95.4) | `sideways_testC_single_page.json` → `inked_single_page`, `ci95` | `sideways_feed/sideways_eval.py` |
| Normal-feed test pile: joins found / right / review | 96.1% (95.6–96.6) / 98.5% (98.2–98.7) / 4.2% (3.4–5.4) | `pile_normal_v2_test.json`, `pile_normal_v2_ci95.json` | `large_piles/run_pile.py`, `pile_ci.py` |
| Sideways test pile | 92.6% (92.1–93.1) / 98.3% (98.1–98.6) / 11.5% (10.3–13.6) | `pile_sideways_test.json`, `pile_sideways_ci95.json` | same |
| Mixed-feed test pile | 90.8% (89.9–91.5) / 96.6% (96.1–97.0) / 13.4% (11.0–15.6) | `pile_mixed_v2_test.json`, `pile_mixed_v2_ci95.json` | `large_piles/solve_pile.py`, `pile_ci.py` |
| Mixed pile with perfect feed routing: joins found | 94.8% | `pile_mixed_v2_oracle_routing.json` → `combined.true_joins_recovered` | `solve_pile.py --oracle-feed` |
| Feed detector, inked strips right | 97.8% normal, 98.9% sideways (single-page tests); 97.5% (`sr_pile10k`, older simulator) / 99.7% (test piles); 95.9% mixed pile (413 wrong) | `feed_net.json`, `pile_mixed_v2_test.json` | `python -m strip.feed_net eval` |

Runs on the same test pile: the sideways pile was scored five times and the normal pile twice
(`model1_reassembly/docs/test_evaluations.md`). The mixed pile reuses their strip images. All
v2 sets use the same simulator settings with no per-page spread (see the model card).
The table gives the last run of each.

## Model 2: readable page

### Frozen test: 25 documents, 59 pages, 4 mm, fully mixed; run once (1 Nov 2026)

Files: `model2_readable_page/results/final/<config>.json`, written by
`pipeline_eval/run_pipeline.py` and run by `pipeline_eval/run_final.sh`. Log:
`results/final/run_final.log`. The test set's ground-truth SHA-256 is in
`results/final/frozen_test_frozen.json`. The text each configuration read is in
`results/final/texts/<config>.json`, and the Stage 1 page groups the frozen configurations
used are in `results/final/stage1_pages.json`. `pipeline_eval/rescore_texts.py` rescores a
texts file without rerunning the pipeline; it reproduces all five frozen-test rows exactly.

| Number | Value | File → field |
|---|---|---|
| Document word recall, full system | 0.706 (0.620–0.777) | `frozen_full.json` → `doc_recall_pooled` |
| Pile precision, full system | 0.729 | `frozen_full.json` → `pile_precision` |
| Standard OCR on Model 1's page | 0.224 (0.194–0.252) | `frozen_today.json` → `doc_recall_pooled` |
| Without word correction | 0.598 (0.514–0.672) | `frozen_nowords.json` |
| Without the gap filler | 0.693 (0.606–0.763) | `frozen_nofill.json` |
| True strip order | 0.773 (0.719–0.821) | `frozen_true.json` |
| 10k-strip pile, same 25 documents, older Stage 1 solution | 0.777 (0.736–0.810) | `pile10k_full.json`; the 10k pile's Stage 1 solution is an older one (`runs/scale/sr_pile10k_solution.json`: the earlier simulator and the earlier pile solver, 71.9% of all joins found), not the current large-pile Model 1, so this row is not comparable with Model 1's current pile results |
| Paired differences: word correction +0.103 (0.085–0.123); filler +0.011 (−0.001–0.025); true order +0.068 (0.012–0.133); full vs today +0.492 (0.407–0.572) | | per-document `doc_recall` in the five `frozen_*.json`, paired bootstrap over documents, seed 0 (§6.5 of `model2_readable_page/docs/readable_pdf_investigation.md`) |
| Without the 7 near-duplicate test pages (24 documents) | 0.706 (0.616–0.781) | `results/final/near_dup_recall.json` → `configs.full`, written by `pipeline_eval/near_dup_recall.py` from `texts/frozen_full.json` and `leakage.json` (the cross-review's hand count gave 0.616–0.782, `docs/REVIEW.md` #3) |
| Recall by word kind, false-word rate (27 per 100 shown, 56% of them real words) | | `error_breakdown.json`, written by `pipeline_eval/error_breakdown.py` |

### Gap filler on real shreds (D2: 19 English pages, a real strip-cut shredder; 5-fold CV)

| Number | Value | File / script |
|---|---|---|
| Red ink that is real ink, adapted filler | 0.830 (0.773–0.897) | `results/d2/fill_cv_d2_pooled.json`, pooled from `results/d2/fill_cv_d2.log` by `gap_filler/pool_d2_cv.py` |
| Lost ink restored, adapted filler | 0.668 (0.610–0.757) | same |
| Same, simulation-only filler | 0.764 (0.713–0.823); 0.165 (0.137–0.206) | same |
| Tesseract word recall, A4 + filler vs Model 1's page | +3.8 points (+1.9 to +5.6), better on 14/19 pages | `results/d2/d2_paired.json`, from `results/d2/eval_d2_cv.json` (`recall`) by `gap_filler/d2_paired.py` (paired bootstrap over pages, seed 0) |

The report (`model2_readable_page/docs/readable_pdf_investigation.md` §6.4) gives intervals that differ from
these in the third decimal (e.g. 0.774–0.897), and +4.3 to +9.7 instead of `d2_paired.json`'s
+4.3 to +9.5 for A4 + filler vs the A4 page without filler: an earlier bootstrap with another
resampling order. The point estimates are identical.

### Gap filler on simulated dev pages (23 pages)

| Number | Value | File |
|---|---|---|
| `fill_v3`: red-ink precision 0.904 (0.845–0.938), lost-ink recall 0.777 (0.722–0.826) | | `results/sim_dev/fill_v3_simdev.log` |
| `fill_v2`: red-ink precision 0.923, lost-ink recall 0.770 | | `results/sim_dev/fill_v2_simdev.log` |

### Development-set numbers

The numbers on the 29-page dev set (`kill_dev`), used to choose settings, are in
`model2_readable_page/docs/readable_pdf_investigation.md` §6.1–6.4. Their run outputs are not shipped; rerun the
scripts named there on `stage2_kill_dev` to reproduce them.
