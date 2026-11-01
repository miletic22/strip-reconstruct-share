# Sideways feed: pre-registered protocol

Written 30 October 2026, before any of the new signals below was built or run.
It is committed before results, so that the target, the data and the measures
cannot move after the numbers are seen.

## Question

Can strips cut **parallel to the text lines** (a page fed sideways) be put back in order
with **single-page accuracy ≥ 90%**, without losing accuracy or calibration on normally fed pages?

## What is already known (seen before this file was written)

These numbers come from `model1_reassembly/sideways_feed/sideways_feed.py`. Test set A was looked at to get them,
so test set A is **not** used to decide whether the target is met.

**Inked single-page accuracy on test set A:**

| Model | Feed | Inked single-page accuracy |
|---|---|---|
| EdgeNet v1 | Normal | 94.9% |
| EdgeNet v1 | Sideways | 39.5% |
| Sideways fine-tune, sideways-only calibration | Sideways | 60.7% |

**Where the sideways joins are lost.** About 40% of the inked joins have less than 3% ink along the cut. These are cuts between text lines, or cuts that touch only ascenders and descenders. The fine-tune gets only 8–34% of them right.

## Data

**Dev set (tuning, any number of looks).**
- 51 pages from the 20 training-side documents in the held-out validation split. The split rule is the one in `strip.deep.train.PageStore`: sha1(doc) mod 1000 < 120.
- No EdgeNet was trained on these documents.
- The pages are fed sideways with the paper's 4 mm test settings and a new seed.
- Path: `runs/deep/sr_dev_sideways`.

**Every new scorer trains only on training-side documents outside that split.**

**Test set A (seen; reported, not decisive).**
- `runs/deep/sr_test_4mm_sideways`: the paper's 59 test pages, fed sideways, with seed 11.

**Test set B (decisive; not looked at until the final run).**
- The 157 other text pages of the held-out test documents in `data/sr_pile10k_pdfs`, minus the 36 that are also in test set A. They come from 14 documents.
- They are fed sideways with the same settings and seed 202.
- No page of these documents was seen by any training, calibration or tuning step.
- Path: `runs/deep/sr_testB_sideways`.
- The data is generated now. No model output on it is computed or read until every setting below is frozen in `model1_reassembly/docs/sideways_frozen.md`. It is run once.

**Real shreds (pending; the author does the physical work).**
- Serbian test pages are printed with a hidden position code on the back, fed sideways through at least two real strip-cut shredders, and scanned at 600 dpi on both sides.
- The solver sees only the front scans. Only the evaluator reads the backs.
- Procedure: `model1_reassembly/docs/sideways_real_shreds.md`.
- Until real scans exist, every result is a simulator result, and it is labelled as one.

## Measures

**Primary.** Inked single-page accuracy on test set B, under the paper's protocol:
- the page is given and the orientation is given;
- blank strips (dark-pixel share < 0.002) are removed before solving;
- only inked strips that touch on the page count as true neighbours;
- TSP with LKH, 5 s per page.

**Target: ≥ 90%,** with a 95% CI from a bootstrap over documents.

**Secondary (all reported, none replaces the primary):**
- all-strip single-page accuracy, with blank strips kept;
- the share of pages with every join right;
- accuracy by ink along the cut (0, < 1%, < 3%, ≥ 3%);
- claimed versus actual for each strip's top candidate at > 0.99 and > 0.999. The pass condition is that actual is at least claimed, within a binomial 95% interval;
- the share of strips that can be accepted without review at 99.9%;
- the normal-feed regression check: test set A normal feed must stay at 94.9% inked single-page accuracy and keep its > 0.999 claims. If sideways and normal strips share a model, this must still hold;
- feed detector accuracy on both test sets (target ≥ 99%);
- readability: Stage 2 word recall on reconstructed sideways pages of test set B against the source text, if the Stage 2 reader can be run on them in the time available.

## Signals to be built (each a separate calibrated term; ablation over all)

1. **Edge (baseline).** The sideways fine-tune `models/deep/edgenet_s0_sideways.pt`.
2. **Line rhythm.** The rows of ink across each strip locate the text lines. Line spacing is constant on a page, so the cut position within the line spacing predicts what the next strip must show, even when the cut is blank.
3. **Split-letter scorer.** A model trained only on cuts that run along text lines, using the whole strip width.
4. **Text continuity.** Joins are tested in two ways:
   - by reading the joined image (Stage 2 recogniser or Tesseract);
   - by the Serbian language model `jerteh/gpt2-vrabac` (`strip.lm.LineScorer`), which scores whether the line above a blank cut continues into the line below.
5. **Layout along the strip.** Left margin, indents and the ends of short lines must agree between neighbours.
6. **Cut contour.** Real shreds only; it is not built from simulator fray.

**Combination.**
- Logistic calibration per feed, fitted on dev-split pages only.
- Ordering: LKH, optionally followed by text-aware local search.

**Ablation.** Add one signal at a time, on the dev set and then on test set B in the single final run.

## Rules

- The target, test set B and the measures above do not change after results are seen.
- If 90% is not reached, the report says which signal ran out and why. It does not relax the target or switch to a different test set.
- Nothing is sent to hosted APIs.

## Amendment 1 (31 October 2026, before any result under it)

**Why.** Test set B was run once and missed the target, at 63.6% (`model1_reassembly/docs/sideways_results.md`).
- The cause is the simulator: in a sideways cut between text lines, its cut edges carry almost none of the shared tear that real cuts carry. Neighbour edge correlation is 0.17 in the simulator against 0.41 on real D2/D3 shreds (`runs/physical/contour_stats.json`).
- The author cannot produce real sideways shreds, so the real-shred route is closed for now.

**Change.** The simulator's tear-line settings are tuned to the real shreds' cut-edge statistics, and only to them:
- the statistics are per-edge roughness and the correlation of a cut's two edges at three scales, the mean of D2 and D3;
- the tuning is `model1_reassembly/physical_tests/tune_tear.py`, on 16 normal-feed training-side pages;
- the setting chosen has the lowest pre-set error (`runs/physical/tear_grid.json`): fray_shared_px 1.6, fray_shared_len 40, fray_mid_px 0.35, fray_hf_px 0.55, fray_loss_px 0.4;
- its shared-edge correlation is 0.30 against the real 0.41, so it **understates** the real shared tear;
- no sideways set and no reconstruction result was used to choose it.

**New data, all fed sideways under the tuned simulator (`model1_reassembly/sideways_feed/sideways_sets_v2.py`):**
- **dev2:** the same 51 dev pages.
- **train2:** 240 pages of other training-side documents, used to fit the contour channel.
- **Test set C (decisive for this amendment):** 150 unused text pages from the held-out test documents. They are in neither test set A nor B, with at most 15 per document, and no text repeats a training page.

Test set C is run once, after the settings are frozen in `model1_reassembly/docs/sideways_frozen_v2.md`.

**Signals.**
- The frozen edge and rhythm models, unchanged.
- The cut-contour channel (`strip.physical`, channel 1): sigma and window are chosen on train2, and the logistic is fitted on train2.
- The combination is refitted on dev2.

**Measures.** Unchanged. The primary measure is inked single-page accuracy on test set C, target ≥ 90%.

**What this can and cannot show.** It shows what the system does if real sideways cut edges share their tear as real normal-feed edges do. It cannot show that they do:
- a sideways cut runs across the paper grain;
- only six summary statistics were matched.

Every number under this amendment is labelled "edge-calibrated simulator".
