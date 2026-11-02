# Sideways pile: frozen settings (before the second run on the test pile)

Written and committed before the test pile (`data/sr_pile_sideways`) was run again. The first
run on it is in `model1_reassembly/docs/sideways_results.md` (edge + edge shape: 66.9% join precision, 51.6% of
joins to review at 99.9%). Everything here was chosen on a separate **dev pile**, and every
number comes from the **edge-calibrated simulator**.

## Dev pile

`data/sr_devpile_sideways` (`model1_reassembly/large_piles/make_pile_sideways.py --dev`): 151 training-side
pages (the 51 dev2 pages and the first 100 train2 pages), fed sideways, seed 3030, half the
strips turned upside down, blank strips kept. 10,678 strips. It shares no document with the
test pile. The edge-shape calibration was fitted on train2, so on the 100 train2 pages it is
fitted on the same pages (different shreds), and dev numbers may be a little optimistic.

## What was tried on the dev pile

| Change | Joins found (inked) | Join precision | Review at 99.9% | Joins accepted without review |
|---|---|---|---|---|
| As in the first test run (ink-profile grouping, break at 15th pct) | 69.8% | 53.5% | 61.0% | 3,127 of 8,009 |
| Grouping off | 69.7% | 76.5% | 49.5% | 2,825 |
| Grouping off + tilt evidence per pair | 69.1% | 77.4% | 46.6% | 2,927 |
| Grouping off + tilt, break at 30th pct | 67.0% | 82.9% | 51.6% | 2,403 |
| Grouping off, break at 5th pct | 70.6% | 73.3% | 51.2% | 2,887 |
| **Grouping off, break at 30th pct (frozen)** | **68.0%** | **82.3%** | **39.9%** | **3,055** |
| Grouping off, break at 50th pct | 65.5% | 91.9% | 49.6% | 2,206 |
| Grouping off, break at 70th pct | 61.8% | 94.2% | 50.3% | 2,002 |

"Accepted without review" counts the joins above the review cut, which are 99.9% right in every
row. On that count the first-run setting and the frozen one are about equal (3,127 against
3,055). The frozen one is chosen because it leaves far less to review: 2,024 joins against
4,882, of which far fewer are wrong (18% of all joins against 47%).

**Text tilt as a page cue** (`model1_reassembly/sideways_feed/sideways_signatures.py`). Every strip of a
page shows the page's feed skew. It is measured by cross-correlating row profiles of 64 px
segments along the strip. Page medians from upright and from turned strips agree (correlation
0.95), but one strip's estimate scatters 0.0031 (tan) within a page against 0.0057 between
pages. That is too weak for single pairs: added to the pair log-odds it lowered top-1, and
added to the join confidence it left the AUC unchanged (0.921 → 0.919). On sliding windows
along solved chains it separates cross-page joins at AUC 0.64 only, because the chains
themselves are page mixtures. **Not used.** Paper tint is not usable in this simulator (each
strip is scanned with its own lighting).

## Frozen configuration

| Part | Setting |
|---|---|
| Shortlist | `strip.scale` with `models/deep/edgenet_s0_sidewaysonly.pt`, `calibration_s0_sidewaysonly.json`, k = 48 |
| Edge shape | `model1_reassembly/large_piles/pile_contour.py`, `models/scale/pile_contour_cal.json` (unchanged) |
| Pile solve | `model1_reassembly/large_piles/run_pile.py <pile> <contour.npz> <out> 3508 2 30`: page grouping off (`min_sim` 2), break cost at the 30th percentile |
| Run on the test pile | `run_pile.py data/sr_pile_sideways runs/scale/sr_pile_sideways_contour.npz runs/scale/sr_pile_sideways_frozen2.json 3508 2 30` |

## Expectation stated before the run

The dev pile improved from 53.5% to 82.3% join precision and from 61% to 40% review. The test
pile is larger (193 pages against 151), so more wrong candidates compete: precision near 75–80%
and review near 45% are expected. Page ARI will stay low; without grouping each page stays in
many pieces.

---

## Freeze 2: full-resolution re-scoring and blank strips kept (before the third test run)

Chosen on the same dev pile, committed before the test pile was run with it.

**Full-resolution re-scoring** (`model1_reassembly/large_piles/pile_rerank.py`). The pile's edge-shape
evidence came from contours pooled to 4 px, which is what fits a comparison of every pair. The
single-page channel works at 1 px. So the shortlisted pairs (64 per view) are compared again at
full resolution, and a gradient-boosted classifier turns seven features into new log-odds: the
shortlist log-odds, the full-resolution correlation, its margins over the view's other
candidates and over the candidate's other suitors, the log-odds margin, the rank, and whether
both contours exist. Fitted on the dev pile; on the half of the dev pages held out from the fit,
top-1 among shortlisted candidates went from 57.3% (shortlist log-odds) to 97.7% (90.8% for the
full-resolution correlation alone). The model applied to the test pile is refitted on all dev
pages.

**Blank strips kept** (`run_pile.py` blank_ink argument, here -1: no strip is set aside). A
sideways pile has a third of its strips with no ink, but each still has two cut edges.

| Dev pile | Joins found (all) | Joins found (inked) | Precision | Review at 99.9% | Pieces per page |
|---|---|---|---|---|---|
| Freeze 1 (grouping off, break 30th pct) | – | 68.0% | 82.3% | 39.9% | 42.1 |
| + full-resolution re-scoring, break 15th pct | – | 95.1% | 96.8% | 10.0% | 31.9 |
| + re-scoring, break 30th pct | 54.3% | 93.1% | 98.7% | 6.5% | 32.8 |
| **+ re-scoring, break 30th pct, blank strips kept** | **89.2%** | 89.2% | **98.9%** | **8.8%** | **8.5** |

Dev numbers are in-sample for the re-scoring model (it was fitted on these pages); the held-out
half above is the honest dev estimate of its ranking.

**Frozen run on the test pile:**
`pile_rerank.py apply data/sr_pile_sideways runs/scale/sr_pile_sideways_contour.npz runs/scale/sr_pile_sideways_rerank.npz`,
then `run_pile.py data/sr_pile_sideways runs/scale/sr_pile_sideways_rerank.npz runs/scale/sr_pile_sideways_frozen3.json 3508 2 30 -1`.

Expectation: below the dev numbers, since the re-scoring model is in-sample on dev and the test
pile is larger (193 pages); join precision above 95% and review under 15% would confirm it.

---

## Freeze 3: edge roughness features, break at the 15th percentile (before the fourth test run)

The normal-feed work (`model1_reassembly/docs/normal_pile_v2_frozen.md`) showed that the re-scoring model needs
each edge's roughness to tell a cut from a straight page edge. Here the sideways model is
refitted with those two features (`models/scale/pile_rerank_sideways9.joblib`). Held-out dev top-1
is 97.6% on a fixed sha1 split of the dev pages. When this freeze was made, the split came from
Python `hash()` and changed every run: 97.4% with the roughness features, 97.7% without them.
The 7-feature figures above are from that random split and were not recomputed.

| Dev pile, blank strips kept | Joins found | Precision | Review at 99.9% | Accepted without review | Pieces per page |
|---|---|---|---|---|---|
| Freeze 2 (7 features, grouping off, break 30th pct) | 89.2% | 98.9% | 8.8% | 8,658 | 8.5 |
| 9 features, grouping off, break 30th pct | 89.2% | 99.2% | 8.0% | 8,716 | 8.5 |
| **9 features, grouping off, break 15th pct (frozen)** | **93.9%** | **99.1%** | 9.7% | **9,012** | **5.2** |
| 9 features, grouping 0.4, break 15th pct | 94.0% | 97.1% | 12.1% | 8,963 | 4.9 |

In the frozen row the confidence ranking is clean: the first wrong join is at rank 8,333 of
9,982, and every join above 0.99 is right. The 10% left for review is the hard tail.

**Frozen run on the test pile:**
`pile_rerank.py apply data/sr_pile_sideways runs/scale/sr_pile_sideways_contour.npz runs/scale/sr_pile_sideways_rerank9.npz --model models/scale/pile_rerank_sideways9.joblib`,
then `run_pile.py data/sr_pile_sideways runs/scale/sr_pile_sideways_rerank9.npz runs/scale/sr_pile_sideways_frozen4.json 3508 2 15 -1`.

Expectation: joins found up from 88.5% by 3–5 points, precision near 98%, review near 12%.
