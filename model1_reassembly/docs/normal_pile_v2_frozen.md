# Normal-feed pile under the edge-calibrated simulator: frozen settings (before the test run)

Written and committed before the normal-feed test pile was solved. It applies the sideways
pile's improvements (`model1_reassembly/docs/sideways_pile_frozen.md`) to ordinary feeding.

## Piles

`model1_reassembly/large_piles/make_pile_normal_v2.py`. Both piles use the tear line tuned to real D2/D3 edges.
Half the strips are turned upside down, and blank strips are kept.

| Pile | Pages | Strips |
|---|---|---|
| Dev: `data/sr_devpile_normal_v2` (51 dev2 pages and the first 100 train2 pages, training side, seed 3031) | 151 | 8,418 |
| Test: `data/sr_pile_normal_v2` (the same 193 held-out pages as `data/sr_pile10k`, seed 2025) | 193 | 10,664 |

`data/sr_pile10k` is the same test pages under the original simulator, whose cut edges barely
match (shared-edge correlation 0.17 against 0.41 on real shreds).

## What was tried on the dev pile

Re-scoring is `model1_reassembly/large_piles/pile_rerank.py` with the normal model
(`models/scale/pile_rerank_normal.joblib`, fitted on the dev pile). "+ roughness" adds the
high-passed roughness of both edges as features.

| Setting | Joins found (all) | Joins found (inked) | Precision | Review at 99.9% | Accepted without review | Pieces per page |
|---|---|---|---|---|---|---|
| Old pipeline (grouping 0.4, break 15th pct, blanks set aside) | 72.8% | 92.5% | 86.0% | 23.6% | 5,344 | 12.2 |
| Re-scoring, same settings | 77.4% | 98.3% | 90.4% | 10.9% | 6,309 | 11.4 |
| Re-scoring, grouping off | 76.0% | 96.6% | 99.3% | 2.0% | 6,205 | 14.0 |
| Re-scoring, grouping off, blanks kept | 96.4% | 96.4% | 99.2% | 99.9% | 8 | 2.9 |
| + roughness, grouping off, blanks set aside | 75.9% | 96.4% | 99.5% | 0.5% | 6,275 | 14.1 |
| + roughness, grouping off, blanks kept | 96.8% | 96.8% | 99.8% | 1.4% | 7,909 | 2.7 |
| + roughness, grouping off, break 30th pct, blanks kept | 93.1% | 93.1% | 99.7% | 1.4% | 7,610 | 4.7 |
| **+ roughness, grouping 0.4, break 15th pct, blanks kept (frozen)** | **97.4%** | 97.4% | **99.3%** | **2.2%** | **7,928** | **2.4** |

**Why the roughness features matter.** Without them, keeping blank strips broke the
confidence. The nine most confident joins were all wrong: blank page-margin strips joined at
their page edge. A page edge is straight, so the contour has nothing to say; the model was
still sure. With the edge roughness as features it learns that a straight edge is not a cut.
Review at 99.9% fell from 99.9% to 1.4–2.2%.

The frozen row has the most joins accepted without review. Note that the re-scoring model is
in-sample on the dev pile. On dev pages held out from its fit, top-1 among shortlisted
candidates is 98.7% against 94.6% for the shortlist alone (fixed sha1 split of the dev pages;
the first report, 97.6% against 94.0%, came from a Python `hash()` split that changed every run).

## Frozen run on the test pile

```
pile_rerank.py apply data/sr_pile_normal_v2 runs/scale/sr_pile_normal_v2_contour.npz runs/scale/sr_pile_normal_v2_rerank.npz --model models/scale/pile_rerank_normal.joblib
run_pile.py data/sr_pile_normal_v2 runs/scale/sr_pile_normal_v2_rerank.npz runs/scale/sr_pile_normal_v2_frozen.json 2480 0.4 15 -1
```

Also run once for comparison: the old pipeline on the same test pile (`sr_pile_normal_v2_sparse.npz`, `2480 0.4 15 0.002`).

**Expectation:** somewhat below dev, since the model is in-sample there and the test pile is
larger. Join precision above 97% and review under 8% would confirm it.

---

## Result on the test pile (31 October 2026, run once)

| Measure | Original simulator, old pipeline (`sr_pile10k`) | Edge-calibrated simulator, old pipeline | **Edge-calibrated simulator, frozen pipeline** |
|---|---|---|---|
| True joins found (all strips) | 71.8% | 72.6% | **96.1%** |
| True joins found (inked strips) | 93.6% | 92.7% | 96.1%* |
| Join precision | 89.4% | 85.4% | **98.5%** |
| Joins to review for 99.9% precision | 19.0% | 24.5% | **4.2%** |
| Joins accepted without review | 6,799 | 6,715 | **9,789** |
| Page grouping (ARI) | 0.61 | 0.62 | **0.83** |
| Pieces per true page | 13.9 | 12.9 | **2.9** |
| Pages with every join right | 0% | 0% | **13%** |

\* With blank strips kept, every strip counts in this measure.

The expectation stated before the run, precision above 97% and review under 8%, is met.

The old pipeline does no better on the edge-calibrated simulator than on the original one. It
never looked at the cut contour, so making the contour realistic does not help it. The gain
comes from reading the contour: at full resolution for each shortlisted pair, with the edge
roughness telling a cut from a page edge, and on blank strips as well. Like the sideways
result, this holds only to the extent that real cuts carry the shared tear the simulator was
tuned to. Real D2/D3 normal-feed shreds do (`runs/physical/contour_stats.json`).
