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
