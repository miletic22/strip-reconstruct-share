# EdgeNet v1 against r2: statistical comparison on dev data

2 Nov 2026. Dev data only: no test pile, no `*_s06` set and neither published benchmark (D1 S-MARQUES,
D2 S-ISRI-OCR) was used. Numbers come from `large_piles/edgenet_analysis.py`
(`runs/robust/edgenet/analysis.json`); the choice rule itself is in `robustness_frozen.md`.

**Models.** v1 = `edgenet_s{0,1,2}.pt` (trained on the tuned shredder only). r2 = `edgenet_r2_s{0,1,2}.pt`,
same architecture, steps and recipe, trained on `cache/sr_r2`: one random shredder profile per page,
each of 30 knobs scaled log-uniformly in 0.5×–2× around the pile settings. Each model has its own
calibration with the disjoint document split (#24).

**Data.**
- 4 normal-feed dev piles of 193 held-out pages each: 3 single profiles (`dev_n1`–`n3`) and one with
  3 profiles (`dev_nmulti`). About 19,400 strip ends with a true successor per pile.
- D3 (S-CDIP): 100 real shredded pages, a dev set here.

**Measure.** Edge-only shortlist top-1: the share of strip ends whose true successor is ranked first
by `strip.scale`. This is one stage of the pile pipeline, not end-to-end pile accuracy.

## 1. Headline

| | v1 (3 seeds) | r2 (3 seeds) | r2 − v1, 95% CI | Test |
|---|---|---|---|---|
| Dev piles top-1, mean of 4 | 0.7214 ± 0.0013 | **0.7509 ± 0.0009** | +2.95 pts | Welch t = 32, p < 10⁻⁴ (n = 3 + 3) |
| S-CDIP page accuracy (TSP) | 93.73 ± 0.62 | **95.32 ± 0.40** | +1.59 [+0.45, +2.85] | Wilcoxon p = 0.021 (pages) |
| S-CDIP edge top-1 | 0.880 ± 0.014 | **0.908 ± 0.012** | +2.8 pts | — |
| S-CDIP perfect pages (of 100) | 64–70 | **70–74** | +5.7 | — |

On every measure the worst r2 seed beats the best v1 seed (dev piles by 2.7 pts, S-CDIP by 0.5 pts).
Seed noise is small next to the effect: the seed sd on the dev piles is about 0.1 pt, and the gain
is about 30 times that.

## 2. Per pile (paired by strip end, CI from a bootstrap over pages)

| Pile | v1 top-1 | r2 top-1 | Δ (pts) | 95% CI | Pages r2 / v1 better | Seed-0 discordant ends r2 / v1 |
|---|---|---|---|---|---|---|
| dev_n1 | 0.736 | 0.750 | +1.4 | [1.0, 1.8] | 77 / 11 | 270 / 38 |
| dev_n2 | 0.737 | 0.756 | +1.9 | [1.5, 2.3] | 118 / 7 | 381 / 29 |
| **dev_n3** | **0.683** | 0.746 | **+6.3** | [5.7, 7.1] | 176 / 1 | 1,362 / 41 |
| dev_nmulti | 0.730 | 0.752 | +2.2 | [1.8, 2.6] | 126 / 9 | 453 / 31 |

Every interval excludes zero. r2 fixes 7–33 strip ends for every one it breaks (McNemar p < 10⁻⁴⁰
on each pile). That p-value treats ends as independent and overstates the evidence; the page
bootstrap intervals are the honest ones.

## 3. Where the gain comes from

**Robustness to the shredder.**
- `dev_n3` has the roughest tear of the three single-profile piles: fray ×1.6–1.9, ink band ×2.0, stretch ×1.9,
  blur floor ×1.7. v1 loses 5.5 pts there against its other piles; r2 loses about 1.
- Spread of top-1 across the 4 piles (best minus worst): **v1 5.5 pts, r2 1.0 pt.**
- 134 pages appear in all of n1, n2 and n3 under different profiles. Their per-page top-1 varies
  across profiles with a mean sd of **2.8 pts for v1 and 0.9 pts for r2**, so r2 is about 3 times
  less sensitive to the shredder.

**Inked strips carry the gain.**
- About 19.5% of strip ends are blank (ink fraction < 0.002). Their top-1 is about 0.01 under both
  models: edges alone cannot place blank strips.
- On inked ends top-1 rises from 0.85–0.91 (v1) to 0.93–0.94 (r2).
- Shortlist recall is 0.71–0.77 for v1 and 0.76–0.78 for r2, and the misses are mostly the blank
  strips. That ceiling is why the
  headline top-1 reads about 0.75 and not about 0.93.

**Hard pages on S-CDIP.**
- The 1.6-pt gain sits entirely in the harder half of pages (as ranked by v1): **+4.1 pts there,
  −0.02 on the easier half.** The worst-decile page accuracy rises from 64.8% to 73.4%.
- 66 of 100 pages tie (most are perfect under both models); 25 favour r2 and 9 favour v1.

**Seed stability.** All three r2 seeds agree on 98.8–99.2% of strip ends, against 95.1–98.3% for v1.
The gap is widest on `dev_n3`.

**Calibration (secondary).**
- The top candidate's calibrated probability, taken at pile scale, is far too low for v1: mean
  0.31–0.42 against a hit rate of about 0.73, ECE 0.31–0.41. For r2 it is 0.62–0.65, ECE 0.10–0.13.
- Both calibrations were fitted at page scale, and the pile-scale map (Phase 2) refits them, so
  this is not a deployment number. It does show r2's scores separate true and false joins more
  cleanly at pile size.
- On S-CDIP the top-5 ECE is similar: 0.082–0.085 for v1, 0.070–0.087 for r2.

## 4. Caveats

- **The dev piles favour r2 by design.** They are drawn from the same profile distribution r2 was
  trained on, and v1 never saw it. S-CDIP is the out-of-simulator check: real shreds, and r2 wins
  there too, but with a smaller margin (+1.6 pts) and a wider interval (+0.45 to +2.85).
- **The piles are not independent samples.** All four are drawn from the same 245-page dev pool,
  so the 4-pile mean is not 4 independent replications.
- **n = 3 seeds per arm.** The Welch test is indicative only. The seed-free evidence is the page
  bootstrap and the fact that the seed ranges do not overlap.
- **Edge-only measure.** The contour, re-scorer and solver stages run on top and may shrink or
  enlarge the gain. End-to-end pile accuracy comes from the Phase 4 test run, after the freeze.
- **D1 and D2 are untested with r2.** The published-benchmark claims (97.8% / 97.6%) rest on v1 and
  must be re-measured with r2 in Phase 4 before they can be restated.
- **Sideways piles were still scoring at writing.** They are reported but do not decide: sideways
  strips are scored by the separately fine-tuned sideways model.

## 5. Conclusion

r2 is better than v1 on dev data at every level checked: seed mean, worst seed, per pile, per page
and on real shreds. The gain is largest exactly where it was aimed: on rough shredder profiles
(+6.3 pts on `dev_n3`) and on hard real pages (+4.1 pts on the harder half of S-CDIP). The
pre-written rule keeps r2. The open question is whether the published D1/D2 margins survive; Phase 4
answers it once.
