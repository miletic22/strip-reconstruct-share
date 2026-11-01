# Sideways feed, amendment 1: frozen settings (before test set C)

Written and committed before any output on test set C was computed. Protocol:
`model1_reassembly/docs/sideways_protocol.md`, amendment 1. Every number here comes from the **edge-calibrated simulator**.

## Frozen configuration

| Part | Setting |
|---|---|
| Edge model | `models/deep/edgenet_s0_sidewaysonly.pt` and `calibration_s0_sidewaysonly.json`, unchanged from the first freeze. |
| Rhythm model | `models/deep/rhythm_s0.pt`, unchanged. |
| Contour channel | `runs/sideways/contour_cal.json` (`strip.physical` channel 1). Sigma 64 px and shift window ±32 px, chosen on train2 by whole-set top-1, which was 74.8%. Logistic fitted on train2. |
| Combination | `runs/sideways/comb2_edge_rhythm_contour.json`. Logistic regression on dev2 pairs within a page. Features: each term, each term times the log ink at the cut, and the log ink. |
| Ordering | LKH TSP, 5 s per page. Pages are given and orientation is given. |
| Run on test C | `sideways_contour.py C`, then `deep.compat` and `deep.rhythm score` on `runs/deep/sr_testC_sideways_v2`, then `sideways_eval.py eval C edge rhythm contour --comb runs/sideways/comb2_edge_rhythm_contour.json`. |

**Test set C has 105 pages from 14 documents, not the 150 stated in the amendment.** 105 is every
unused text page of the held-out test documents that passes the page rules: no tables, at most 15
per document, no text repeating a training page. The count was fixed when the set was built,
before any output on it.

## Dev2 ablation (edge-calibrated simulator, 51 pages, 20 documents)

| Signals | Inked single-page accuracy | 95% CI | All joins right | 0 ink | < 1% | < 3% | ≥ 3% | > 0.999 claims (right) |
|---|---|---|---|---|---|---|---|---|
| Edge | 58.4% | 48.9–66.3 | 2.0% | 6.5 | 19.0 | 39.2 | 82.3 | 21.4% (100%) |
| Edge + rhythm | 59.4% | 50.2–67.2 | 2.0% | 7.3 | 19.3 | 42.2 | 82.9 | 21.3% (100%) |
| Edge + contour | 92.4% | 89.8–94.3 | 23.5% | 67.3 | 90.2 | 93.6 | 97.7 | 69.4% (100%) |
| **Edge + rhythm + contour (frozen)** | **92.6%** | **90.0–94.7** | 23.5% | 66.9 | 91.5 | 94.3 | 97.9 | 69.1% (100%) |

The four ink columns are accuracy by ink along the cut, in %. The rhythm term adds +0.3 points
with the contour, which is within noise. It is kept because it was in the first freeze and costs
nothing at run time.

## Expectation stated before the run

Dev2 is at 92.6%, with the bottom of its CI at 90.0%. Test set C should land near 90%, and may
fall below it.

The contour strength in this simulator is below the real one: shared-edge correlation 0.30 against
0.41, and contour-only top-1 75% here against 83–93% on real D2/D3. If real sideways edges tear
like real normal-feed edges, real results would be at least this good. That condition has not
been tested.
