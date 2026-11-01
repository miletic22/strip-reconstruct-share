# Sideways feed: results

The protocol is `model1_reassembly/docs/sideways_protocol.md` and the frozen settings are in `model1_reassembly/docs/sideways_frozen.md`. Test set B was run once, on 30 October 2026. All numbers are on **simulated** shreds.

## Answer

**The ≥ 90% target is not met.** On test set B (157 pages, 14 held-out documents), the frozen system reaches **63.6%** inked single-page accuracy (95% CI 59.0–67.6). The pre-registered rule applies: the target stays where it is, and the gap is explained below.

## Primary and secondary measures

Inked single-page accuracy, with a bootstrap 95% CI over documents. "Joins taken without review" is the share of strips whose top candidate is claimed at > 99.9%; the claim's actual accuracy is in brackets.

| Set | Signals | Accuracy | 95% CI | Pages all right | Joins taken without review |
|---|---|---|---|---|---|
| **B** (decisive) | Edge (sideways-only) | 62.9% | 58.4–66.8 | 0% | 28.4% (100%, CI low 99.83%) |
| **B** (decisive) | **Edge + rhythm (frozen)** | **63.6%** | **59.0–67.6** | 0% | 28.8% (100%, 2,249 of 2,249) |
| A (seen) | Edge (sideways-only) | 64.1% | 60.5–68.2 | 1.7% | 29.3% (100%) |
| A (seen) | Edge + rhythm | 63.5% | 59.4–67.7 | 0% | 29.3% (100%) |
| A, earlier | Mixed-feed fine-tune | 60.7% | – | – | – |
| A, earlier | EdgeNet v1, no sideways training | 39.5% | – | – | – |
| A, normal feed | EdgeNet v1 (unchanged) | 94.9% | – | – | – |

**By ink along the cut, test set B, frozen system:**

| Ink along the cut | Share of joins | Accuracy |
|---|---|---|
| 0 | 11.6% | 8.7% |
| < 1% | 17.7% | 18.0% |
| < 3% | 12.9% | 51.1% |
| ≥ 3% | 57.8% | **92.1%** |

- **Calibration holds.** Every join claimed above 99.9% on test set B was right: 2,249 of 2,249, lower bound 99.84%. Above 99% it was 2,613 of 2,614. The system is safe; it just has to send most joins to review.
- **The rhythm signal is not significant on the test sets** (+0.7 points on B, −0.6 points on A). It added +3.8 points on dev, which did not carry over.
- **Feed detector.** The bag-level decision was right on all sets. Strip by strip it was 91–97% right, below the 99% target, and the numbers on B are not blind (see the deviation in `model1_reassembly/docs/sideways_frozen.md`).

## Why 90% is not reached: which signal runs out

1. **Cuts through text are close to solved.** 92% of these joins are right on test set B, against 31.8% for EdgeNet v1. They are 58% of all joins.
2. **About 29% of joins have under 1% ink at the cut, and nothing tried here exceeds about 20% on them.** Each signal was measured on dev, with ground truth only for diagnosis:
   - edge model: 9–21%;
   - line rhythm: even with the page's true line spacing given, 23–31%. These pages are forms with headings and tables, so the spacing is irregular;
   - text continuity: with the true fragments given, OCR plus the Serbian language model gets 19.7% top-1 among about 15 candidates;
   - whether a line continues the sentence above it is weakly predictable on form-like official text.
3. **The arithmetic.** With 29% of joins at about 15% and 71% at about 85%, single-page accuracy sits near 65%. That is where it landed.

## What would close the gap

In the simulator, the evidence for a blank cut is almost entirely gone, but on real paper it is not.
- **The cut edge's shape is shared by the two neighbouring strips.** On real shreds the two edges correlate at 0.32–0.38. The simulator reproduces almost none of this: 0.03 (`runs/physical/README.md`).
- **On real normal-feed shreds this fixed the same problem.** The cut-contour channel lifted sparse-ink cuts from 55% to 93% on D3 and from 64% to 100% on D2. Single-page accuracy went from 93.4% to 99.5% on D3.
- **The contour does not depend on the feed direction.** One caveat: a sideways cut runs across the paper grain, not along it. That may change how the edge tears, in either direction.

So whether sideways-fed real shreds reach 90% is an open question that only real shreds can answer.

**The decisive next step** is the print-and-shred procedure in `model1_reassembly/docs/sideways_real_shreds.md`. After it:
1. write the back-code decoder and check it;
2. fit the contour channel on the first real sideways bag;
3. run the frozen system plus contour, once, on the second bag.

## Files

- **Models** (local; not committed):
  - `models/deep/edgenet_s0_sidewaysonly.pt` with `calibration_s0_sidewaysonly.json`;
  - `models/deep/rhythm_s0.pt`.
- **Results:** `runs/sideways/{dev,A,B}/eval_*.json`, `runs/sideways/feed_detector.json`.
- **Code:**
  - `src/strip/deep/rhythm.py`;
  - `model1_reassembly/sideways_feed/sideways_eval.py`, `sideways_sets.py`, `feed_detector.py`;
  - `model1_reassembly/physical_tests/make_sideways_print.py`.

---

## Amendment 1: edge-calibrated simulator, test set C (31 October 2026, run once)

The protocol is amendment 1 in `model1_reassembly/docs/sideways_protocol.md`, and the frozen settings are in `model1_reassembly/docs/sideways_frozen_v2.md`. Test set C has 105 unused pages from 14 held-out test documents, which appear in neither test set A nor B.

### Answer

**The target is met under the edge-calibrated simulator:** **94.7%** inked single-page accuracy, with a 95% CI of 93.7–95.4 over documents.

This holds only if real sideways cut edges share their tear as real normal-feed edges do. That is the one thing this amendment cannot check.

### Ablation on test set C

| Signals | Accuracy | 95% CI | Pages all right | 0 ink | < 1% | < 3% | ≥ 3% | Taken without review at > 99.9% (right) |
|---|---|---|---|---|---|---|---|---|
| Edge | 62.7% | 56.5–68.0 | 0% | 8.6 | 13.7 | 47.3 | 92.9 | 27.4% (100%) |
| Edge + rhythm | 62.7% | 57.0–67.7 | 0% | 8.8 | 13.7 | 46.9 | 93.0 | 27.6% (100%) |
| Edge + contour | 94.5% | 93.5–95.2 | 15.2% | 82.9 | 91.8 | 92.7 | 98.0 | 72.0% (100%) |
| **Edge + rhythm + contour (frozen)** | **94.7%** | **93.7–95.4** | 14.3% | 83.1 | 91.7 | 93.1 | 98.1 | **71.1% (3,745 of 3,745)** |

The four ink columns are accuracy by ink along the cut, in %. On test set C, 9.1% of joins have zero ink, 19.3% have under 1%, 14.2% have under 3%, and 57.3% have 3% or more.

- **The contour channel carries the result:** +31.8 points over edge and rhythm. Rhythm adds nothing measurable on any test set.
- **Calibration holds.** Every join claimed above 99.9% was right: 3,745 of 3,745, lower bound 99.90%. Above 99%: 4,298 of 4,299. 71% of strips can be accepted without review, against 29% without the contour.
- **Few pages are perfect: 14%.** About 5% of joins per page still go wrong, mostly zero-ink cuts at 83%. A reviewer working from the margin-ranked queue would fix them.

### What makes this result conditional

1. **The simulator's tear line is tuned to real cuts, not to sideways real cuts.** The statistics come from D2/D3, which are normal-feed shreds cut along the paper grain. A sideways cut runs across the grain.
2. **The simulator still understates the real shared tear,** at 0.30 against 0.41 correlation, so on that count this result is conservative.
3. **Only six summary statistics were matched.** Other properties of real edges, such as the size and spacing of torn-out fibres, are the simulator's own.
4. **Pages are given, and orientation is given.** That is the single-page protocol. Mixed piles and upside-down strips are not covered here.

Any real sideways shreds would turn this simulator result into evidence: the procedure is in
`model1_reassembly/docs/sideways_real_shreds.md`.

---

## Large mixed pile, fed sideways (31 October 2026, edge-calibrated simulator, run once)

This is the 10k-pile test run on sideways strips. It uses the same 193 held-out test-document pages as `data/sr_pile10k`, fed sideways. All strips are mixed together, half are turned upside down, blank strips are kept, and pages are **not** given:
- the pile is `data/sr_pile_sideways` (`model1_reassembly/large_piles/make_pile_sideways.py`): 13,823 strips, or 27,646 views counting both orientations;
- the pipeline is `model1_reassembly/large_piles/run_pile.py`, unchanged except for the page width across the cuts, which is 3,508 px for an A4 page fed sideways.

**Edge-shape evidence at pile scale.** `model1_reassembly/large_piles/pile_contour.py` adds this to the shortlist:
- the edges are high-passed at σ 64, pooled to 4 px, and compared across all pairs on the GPU;
- the 16 best edge-shape candidates per view are added to the edge model's 48;
- the calibration is fitted on train2 only.

Edge evidence and edge-shape evidence are added as a plain sum of log-likelihood ratios, as on the real D3 set. Some of these pages also appear in test sets A, B and C, which do not touch the pile task or its settings.

**Joins between inked strips** (both are strips with ink; the first two rows are measured over all candidates in the pile):

| Measure | Normal feed, 10k pile (original simulator) | Sideways, edge only | **Sideways, edge + edge shape** |
|---|---|---|---|
| True successor in the shortlist | 98.6% | 47.9% | **92.1%** |
| True successor ranked first in the whole pile | 94.4% | 38.7% | **79.0%** |
| True joins found by the solver | 93.6% | 38.7% | **82.3%** |

**Whole pile:**

| Measure | Normal feed, 10k pile (original simulator) | Sideways, edge only | **Sideways, edge + edge shape** |
|---|---|---|---|
| Join precision | 89.4% | 34.8% | **66.9%** |
| Page grouping (ARI) | 0.61 | 0.06 | **0.13** |
| Pieces per true page | 13.9 | 41.5 | 26.5 |
| Joins to review for 99.9% precision | 19.1% | 70.6% | 51.6% |
| Blank strips (set aside) | 2,355 | 3,448 | 3,448 |

### What this shows

1. **On a sideways pile, the edge model alone fails at the first step.** Its coarse shortlist misses the true successor for 52% of inked strips. Sideways strips all carry long text lines, so their pooled edge embeddings crowd together. The edge-shape signal brings the shortlist back to 92% and nearly doubles the joins found.
2. **Page grouping is the bottleneck.** The page signature reads the ink profile along each strip. For normal feed that is the text-line positions every strip of a page shares; for sideways strips it is word positions within one line, which no other strip shares. Pages come out in about 26 pieces each, and many joins happen between pages, so join precision is only 67%.
3. **Joins inside correctly grouped regions are mostly right.** 82% of true inked joins are found, against 94% for normal feed.

### Next step this points to

**A page signature for sideways strips.** Strips of one page share things that a single line does not:
- the tilt of the text lines against the cut (the page's feed skew);
- paper tint and toner;
- the text block's margins along the strip.

Until such a signature exists, mixed sideways piles need either pages pre-sorted (the single-page result above, 94.7%) or heavy review. The tilt is my lead candidate; I have not measured it.

## Large mixed pile, fed sideways: second run with dev-pile settings (31 October 2026, run once)

Settings were chosen on a separate dev pile of 151 training-side pages and frozen before this run
(`model1_reassembly/docs/sideways_pile_frozen.md`). Two things changed: the ink-profile page grouping is switched
off, because for sideways strips it mostly merged fragments of different pages, and the break
cost is set at the 30th percentile instead of the 15th. Nothing else changed: same pile, same
shortlist, same edge-shape evidence.

| Measure | Normal feed, 10k pile | Sideways, first run | **Sideways, frozen settings** |
|---|---|---|---|
| True joins found (inked) | 93.6% | 82.3% | **79.0%** |
| Join precision | 89.4% | 66.9% | **89.8%** |
| Joins made | – | 11,364 | 8,134 |
| Joins to review for 99.9% precision | 19.1% | 51.6% (5,859 joins) | **39.3% (3,196 joins)** |
| Joins accepted without review | – | 5,505 | 4,938 |
| Page grouping (ARI) | 0.61 | 0.13 | 0.13 |
| Pieces per true page | 13.9 | 26.5 | 33.5 |

The dev pile predicted 75–80% precision and about 45% review. The test pile came out better on
both.

### What this shows

1. **Join precision now matches the normal-feed pile.** Nine joins in ten are right. Before, the
   wrong page groups forced the solver to join fragments of different pages.
2. **The cost is a little recall and longer review queues per page.** 3.3 points fewer true
   inked joins are found, and 567 fewer joins clear the 99.9% bar. But the review queue is about
   half as long (3,196 joins against 5,859), and far fewer of those joins are wrong.
3. **Pages still come out in pieces** (about 33 per page). There is still no page signature
   for sideways strips. The text tilt against the cut is a real page cue in the simulator: page
   medians from upright and turned strips agree at 0.95. But one strip's tilt is too noisy to
   help single joins or confidence (`model1_reassembly/docs/sideways_pile_frozen.md`). Reassembling pieces into
   pages is left to the reviewer, or to a stronger cue on real scans, such as paper tint when
   strips are scanned together.

All of this is on the edge-calibrated simulator, with the same condition as above: real
sideways cuts are assumed to tear like real normal-feed cuts.

## Large mixed pile, fed sideways: third run, full-resolution re-scoring (31 October 2026, run once)

Frozen before the run (`model1_reassembly/docs/sideways_pile_frozen.md`, freeze 2), chosen on the dev pile only:
- **Full-resolution re-scoring** (`model1_reassembly/large_piles/pile_rerank.py`). The shortlisted pairs are
  compared again on the cut contour at 1 px instead of 4 px. A classifier fitted on the dev
  pile combines the result with the shortlist evidence.
- **Blank strips kept.** A third of a sideways pile has no ink, but every strip still has two
  cut edges that can place it.

| Measure | Normal feed, 10k pile | Sideways, first run | Sideways, second run | **Sideways, third run** |
|---|---|---|---|---|
| True joins found (all strips) | – | – | 53.6% | **88.5%** |
| True joins found (inked strips) | 93.6% | 82.3% | 79.0% | 88.5%* |
| Join precision | 89.4% | 66.9% | 89.8% | **98.4%** |
| Joins to review for 99.9% precision | 19.1% | 51.6% | 39.3% | **11.8%** |
| Joins accepted without review | – | 5,505 | 4,938 | **10,812** |
| Page grouping (ARI) | 0.61 | 0.13 | 0.13 | 0.33 |
| Pieces per true page | 13.9 | 26.5 | 33.5 | **9.1** |

\* With blank strips kept, every strip counts as inked in this measure.

The expectation stated before the run was precision above 95% and review under 15%. Both are
met. On the sideways pile, the system now finds nine true joins in ten. Of the joins it makes,
98.4% are right. A reviewer checks one join in nine.

Same condition as everywhere above: this uses the edge-calibrated simulator. The gain comes
almost entirely from the cut contour, so it holds only if real sideways cuts tear like real
normal-feed cuts.

## Large mixed pile, fed sideways: fourth run, edge roughness (31 October 2026, run once)

Freeze 3 in `model1_reassembly/docs/sideways_pile_frozen.md`. The re-scoring model also sees each edge's
roughness, and the break cost is at the 15th percentile.

| Measure | Third run | **Fourth run** |
|---|---|---|
| True joins found (all strips) | 88.5% | **92.6%** |
| Join precision | 98.4% | 98.3% |
| Joins to review for 99.9% precision | 11.8% | 11.5% |
| Joins accepted without review | 10,812 | **11,360** |
| Page grouping (ARI) | 0.33 | 0.47 |
| Pieces per true page | 9.1 | **6.2** |

The expectation was joins found up by 3–5 points (it rose 4.1), precision near 98%, and review
near 12%. All three were met.
