# Robustness round: frozen settings (draft, not frozen)

Status: **draft.** Phases 1 and 2 of `robustness_plan.md` are in progress. This file becomes the
freeze (Phase 3) once Goran approves it. No test set exists yet.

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
