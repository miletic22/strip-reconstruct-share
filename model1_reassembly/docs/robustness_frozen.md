# Robustness round: frozen settings

Status: **frozen 2 Nov 2026 (Phase 3 of `robustness_plan.md`).** Phases 1 and 2 are done.

**Phase 4 will not be run (decided 3 Nov 2026).** The blind test on 500 new documents
(`fresh_docs_test.md`, results in `fresh_docs_results.md`) replaces it: it tests the same frozen
system on documents never used before, scored blind, at 9 shredder settings. The Phase 4 sets
below were never built, so the 193 old test pages have not been scored again. Everything below was chosen
on dev data only.

## EdgeNet choice rule (written 2 Nov 2026, before any r2 EdgeNet was trained or scored)

EdgeNet r2 is trained with seeds 0, 1 and 2 on `runs/robust/cache/sr_r2` (one shredder profile
per page, R = 2 around the pile settings). EdgeNet v1 is seeds 0, 1 and 2 of
`models/deep/edgenet_s{0,1,2}.pt`. Every model gets its own calibration from
`strip.deep.calibrate` with the disjoint document split (#24): v1 on its own caches
(`sr_v1`, `sr_v2`), r2 on `sr_r2`, through `single_page/eval_seeds.py run --stage all --raw`.

Two dev measures, each the mean over the three seeds:
1. **Dev piles:** edge-only shortlist top-1 (`large_piles/shortlist_stats.py`, `strip.scale`
   output, views with a true successor) on the four normal-feed dev piles
   (`dev_n1`, `dev_n2`, `dev_n3`, `dev_nmulti`), averaged over the piles.
2. **D3 dev set (S-CDIP):** single-page accuracy with the TSP solver
   (`bench_s_cdip.json`, `single_tsp` mean).

**r2 replaces v1 only if its seed mean is higher on both measures.** Otherwise v1 stays, and
only its calibrations are refitted. The sideways dev piles and the edge top-1 on S-CDIP are
reported but do not decide. The choice is recorded here before anything downstream (contour,
re-scorer, join calibration) is fitted.

## EdgeNet choice (applied 2 Nov 2026, 10:11, before any downstream fit)

`large_piles/edgenet_compare.py runs/robust/edgenet/compare.json`, seed means (sd over 3 seeds):

| Measure | v1 | r2 | Decides |
|---|---|---|---|
| Dev piles, edge-only top-1 (n1, n2, n3, nmulti) | 0.7214 (0.0013) | **0.7509** (0.0009) | yes |
| S-CDIP single-page accuracy, TSP | 93.73 (0.62) | **95.32** (0.40) | yes |
| Dev sideways piles, edge-only top-1 | 0.0848 | still scoring when the rule was applied; in the analysis | no |
| S-CDIP edge top-1 (same1) | 0.880 | 0.908 | no |

r2 is higher on both deciding measures: **EdgeNet r2 replaces v1.** Seed 0
(`models/deep/edgenet_r2_s0.pt`) is the pipeline model, as `edgenet_s0.pt` was for v1; it gets
the sideways fine-tune of TRAINING.md §3 and the calibrations below. A statistical comparison
is in `robustness_edgenet_analysis.md`.

## D1/D2 re-measurement (registered 2 Nov 2026, before any D1/D2 number for r2 existed)

At Goran's request the published benchmarks are re-measured now, after the EdgeNet choice above.
Report only: no model, calibration or setting is chosen or changed from these numbers. Protocol as
`results/seeds_summary.json` (`single_page/eval_seeds.py`, `single_tsp` mean, mirror TTA, 3 seeds), each
model with its own disjoint-split calibration fitted earlier (S-CDIP dev). v1 is re-run the same way,
so the old published numbers (old, overlapping calibration split) and the new v1 numbers are both shown.

Calibration files used (SHA256):

```
8c6329d31e3aab637d2ab118546848c413fd08b1baefca5ff3f19abc6fee99f6  runs/robust/edgenet/v1_s0/calibration.json
ae1edc726fd7cadf220e5cda4d9fc9f7ed33c146c0c5715026efb4bf29571940  runs/robust/edgenet/v1_s1/calibration.json
5b922252d739baf751c635b7d2947c0af597c3cfa7c59c4ff6128a51a1b3add6  runs/robust/edgenet/v1_s2/calibration.json
1ab8ea065d623410ba3fbcff1fc8bec7b67094e36a58cbb72ce87bb4b6bfb865  runs/robust/edgenet/r2_s0/calibration.json
53777871fb1d07904115f340014cf19c3cef85fb9184e7f92e93be2597703b3e  runs/robust/edgenet/r2_s1/calibration.json
d7e837f38a093cb111eb25a4a8e00cf1a5030f5175bea576fa92611ef9ab6490  runs/robust/edgenet/r2_s2/calibration.json
b29de7b229d89f9396811b72c54fd1f566b9a55ddd9576f7bf07e48a17377f25  models/deep/edgenet_s0.pt
8caf16fd37fc50c513186e608be8a18db39decea96f40a036e36d30e7f2439ee  models/deep/edgenet_s1.pt
ad45c9b1a3470d9912a6ce647560c01ca25558ef3ecca03f275c843234e38603  models/deep/edgenet_s2.pt
02d25f2ff474cbe58e56439bf25bd8322e124be5e252d5a4112d49f000cc9691  models/deep/edgenet_r2_s0.pt
4e24d507756c00f65517f5465d9b1bc85400e3eb0a21dbadf4242124bedaeff0  models/deep/edgenet_r2_s1.pt
38c1936f6c5e38c7f145874cdd23f04af4d16d004c254a7c08cc64dca940ab2d  models/deep/edgenet_r2_s2.pt
```

Results (2 Nov 2026, 11:10; `results/edgenet_r2_vs_v1.json`, `single_tsp` mean ± sd over 3 seeds):

| Set | v1 as published | v1 re-run | r2 | r2 − v1 (paired by page, 95% CI) | Published best |
|---|---|---|---|---|---|
| D1 S-MARQUES (60 pages) | 97.84 | 97.89 ± 0.40 | 97.84 ± 0.14 | −0.04 [−0.42, +0.30], Wilcoxon p = 1.0 | 96.8 |
| D2 S-ISRI-OCR (20 pages) | 97.58 | 97.58 ± 0.56 | 98.52 ± 0.00 | +0.94 [−0.24, +2.36], Wilcoxon p = 0.25 | 95.4 |

No setting was changed because of these numbers.

## The frozen pipeline: `models/scale/pipeline_r2.json`

`large_piles/solve_pile.py <pile> <out> --pipeline models/scale/pipeline_r2.json`. The feed
detector routes each pile on its own (no feed truth is read); each feed then runs its own models:

| Part | Normal feed | Sideways feed |
|---|---|---|
| Feed detector | `models/feed_net.pt` (unchanged) | same |
| EdgeNet | `deep/edgenet_r2_s0.pt` | `deep/edgenet_r2_s0_sidewaysonly.pt` |
| Edge calibration (disjoint split + pile block `a·L + b + c·log(m − 1)`) | `deep/calibration_r2_s0.json` | `deep/calibration_r2_s0_sidewaysonly.json` |
| Contour calibration (flips on) | `scale/pile_contour_cal_r2_normal.json` | `scale/pile_contour_cal_r2_sideways.json` |
| Re-scorer (full fit of the cross-fitted GBM) | `scale/pile_rerank_r2_normal.joblib` | `scale/pile_rerank_r2_sideways.joblib` |
| Solver run (`k`, `λ`, `iters`, `seed`) | `2480 0.4 15 -1` | `3508 2 15 -1` |
| Join calibration (Platt on margin) | `scale/pile_join_cal_r2_normal.json` | `scale/pile_join_cal_r2_sideways.json` |

Commands for every fit: `TRAINING.md` §8.

**Feed detector.** `feed_net_r2.pt`, retrained on the Phase 1 training cases, routed the
all-normal dev pile `dev_n1` as mixed (748 strips misrouted), while `feed_net.pt` routed every
single-feed dev pile without a misrouted strip (`large_piles/feed_route_report.py`,
`runs/robust/feed/route_dev.json`). `feed_net.pt` stays.

**Code.** Commit `6d4abd8` (branch `claude/robustness-train-73bad1`); the freeze commit changes no
code, only docs, model files and `SHA256SUMS`.

SHA256 of every file the pipeline loads (all also in `models/SHA256SUMS`):

```
6eb1e6fd86ab85b3270078c640fb3a54ac92f8df787960af65b05dd02ef2e611  models/scale/pipeline_r2.json
4442195233fffdc17b96fc98b7d7e5b15fc70bd0020f6a28ee9181ae53e9a0e4  models/feed_net.pt
02d25f2ff474cbe58e56439bf25bd8322e124be5e252d5a4112d49f000cc9691  models/deep/edgenet_r2_s0.pt
e94a84559b53b69c43d81e0fbbe4e5cedaa8909fcc59b52086c5b0c6def54d1d  models/deep/calibration_r2_s0.json
d3d01b7b9020501ed3833dfabcbde0c5f9904d1dd656e7b4a1d1a79efa55da7f  models/scale/pile_contour_cal_r2_normal.json
70bdd75f76cbb608d933f346edd90938d0d5d2cad4003296d261a260f0e89769  models/scale/pile_rerank_r2_normal.joblib
be7edf140c333aba5cafc33bcf80c21b09a9adcef6f33a543427d917068c2ec6  models/scale/pile_join_cal_r2_normal.json
eadaea9ed4daeabe983a6141de66f0bde4804d9e83b199186e76d64209772257  models/deep/edgenet_r2_s0_sidewaysonly.pt
dd66fa49bfb867a8a816e171e40e7bb3ce9c6b02098b393311a2ceef602b302e  models/deep/calibration_r2_s0_sidewaysonly.json
3c7bcc22b363f1d41fe83aee829082db9a613732ee2190d767900c382f5d2ab9  models/scale/pile_contour_cal_r2_sideways.json
fbcb629d82a62a517244f15658bc1328d1de35a62e54cc0220def6cb08baac26  models/scale/pile_rerank_r2_sideways.joblib
9d51b5c02033c93fe73168670c139b623046b08346328e65ad5bd281ed36c794  models/scale/pile_join_cal_r2_sideways.json
```

## Dev results of the frozen pipeline (report only)

Routed solves of the nine dev piles with out-of-fold re-scores (each pile scored by the fold
model that did not see its pages) and no join calibration; these are the solves the join
calibrations were fitted on (`runs/robust/dev/<pile>/result.json`).

| Dev pile | Routed as | Inked strips misrouted | Joins | Join precision | True joins found | Review for 99% | Review for 99.9% |
|---|---|---|---|---|---|---|---|
| dev_n1 | normal | 0 | 9,508 | 97.5% | 96.3% | 2.2% | 5.0% |
| dev_n2 | normal | 0 | 9,612 | 98.6% | 97.9% | 0.7% | 4.3% |
| dev_n3 | normal | 0 | 9,600 | 97.2% | 95.9% | 2.8% | 5.2% |
| dev_nmulti | normal | 0 | 9,431 | 95.2% | 92.5% | 6.0% | 15.4% |
| dev_s1 | sideways | 0 | 11,884 | 98.4% | 90.6% | 3.7% | 9.8% |
| dev_s2 | sideways | 0 | 12,253 | 99.2% | 94.3% | 0.0% | 5.8% |
| dev_s3 | sideways | 0 | 10,593 | 86.4% | 71.5% | 23.6% | 34.5% |
| dev_smulti | sideways | 0 | 11,272 | 94.1% | 82.6% | 12.5% | 99.9% |
| dev_mixed | mixed (52.5% sideways) | 120 of 8,971 | 9,994 | 92.6% | 82.6% | 16.2% | 55.2% |

Join calibrations (`join_cal.py fit-many`, Platt on margin): normal feed fitted on 42,658
joins (1,304 wrong) from dev_n1–n3, dev_nmulti and the normal part of dev_mixed; sideways on
51,489 joins (2,933 wrong) from dev_s1–s3, dev_smulti and the sideways part of dev_mixed.
In-sample reliability per pile is stored in each file (`dev_reliability`): ECE 0.008–0.020 on
the normal piles, 0.037–0.079 on the sideways piles. dev_s3 (the harshest sideways profile)
is the weak case: precision 86.4%.

## Phase 4 test sets (seeds fixed here; never built, replaced by the blind test)

The 193 held-out test pages of `data/sr_pile10k_pdfs`, shredded anew
(`make_profile_sets.TEST`, `TEST_C`). Profile factors for every set:
`results/robustness_test_profiles.json` (written by `make_profile_sets.py profiles` without
shredding; SHA256 `2e7a835e07ea7f6033dca3dd40bb48ba29b36c8aa40653b05f4e5436c8427fff`; a rerun
gives the same file).

| Set | Feed | Profiles | Seed |
|---|---|---|---|
| test_n1 | normal | low corner (every knob × 0.5) | 8101 |
| test_n2, test_n3, test_n4 | normal | random in range | 8102, 8103, 8104 |
| test_s1 | sideways | high corner (every knob × 2) | 8111 |
| test_s2 | sideways | tuned (D2/D3 settings, every knob × 1) | 8112 |
| test_s3, test_s4 | sideways | random | 8113, 8114 |
| test_nmulti | normal | 3 random | 8121 |
| test_smulti | sideways | 3 random | 8122 |
| test_mixed | both | random | 8131 |
| testC_r1, testC_r2 | sideways, single page (the 105 test C pages) | random | 8201, 8202 |

## Phase 4 commands (to run once, after Goran's go)

```bash
T=data/sr_robust_test
for s in test_n1 test_n2 test_n3 test_n4 test_s1 test_s2 test_s3 test_s4 test_nmulti test_smulti test_mixed; do
  uv run python model1_reassembly/large_piles/make_profile_sets.py test $s $T
  uv run python model1_reassembly/large_piles/solve_pile.py $T/$s runs/robust/test/$s --pipeline models/scale/pipeline_r2.json
  uv run python model1_reassembly/large_piles/pile_ci.py $T/$s runs/robust/test/$s/*_solution.json
done
for s in testC_r1 testC_r2; do
  uv run python model1_reassembly/large_piles/make_profile_sets.py testc $s $T
done
```

Each line runs through `tools/run_pool.py --cap 80 --hard 90`, one pile at a time. Test C is
scored as the spread-0.6 test C was (`spread06_results.md`: inked single-page accuracy, page
bootstrap), with the r2 sideways EdgeNet and its calibration in place of v1.

## What is reported (stated before the test)

Report only, no pass/fail thresholds (`robustness_plan.md`). Per pile: joins found, join
precision, true joins found, review share for 99% and 99.9% precision, ECE of the calibrated
join score and feed-routing errors, each with a page-bootstrap 95% interval. The headline is
the **worst pile**, with the mean and the per-pile table. The old test piles and the spread-0.6
piles are re-run with this pipeline and reported as previously seen sets. Nothing is re-tuned
after the test.

The fresh-document test (`fresh_docs_test.md`) is a separate report-only test on new
documents; its 36 blind heaps are built, and no model has been run on them.
