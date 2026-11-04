# Fresh-document blind test: Model 1 (r2) results (3 Nov 2026)

The test designed in `fresh_docs_test.md`, run once with the frozen r2 pipeline
(`robustness_frozen.md`, `models/scale/pipeline_r2.json`): 895 pages from about 500 Serbian
official documents that no model, calibration or setting had seen, shredded with 9 shredder
settings, 4 blind heaps per setting (36 heaps, 10,600 to 14,400 strips each, half the strips
turned, blank strips kept). The feed detector routed every heap on its own. Nothing was chosen or
tuned on these heaps. Model 2 has not been run.

Numbers: `results/fresh_docs_model1.json`, made by

```bash
uv run python model1_reassembly/fresh_docs/report.py data/sr_fresh data/sr_fresh_pdfs/sources.json \
    --json model1_reassembly/results/fresh_docs_model1.json
```

Precision is the share of the joins made that are true; found is the share of true joins made;
the review shares are the share of joins a person checks, most doubtful first by the solver's join
confidence, before precision reaches 99% or 99.9%. All pooled over a setting's 4 heaps.

## Overall

Over all 36 heaps (500 documents, every setting weighted by its joins): **94.0% precision**
[93.6, 94.3] and **90.9% of true joins found** [90.4, 91.3], 95% intervals from resampling whole
documents. On the five settings closest to the profiles the pipeline was tuned on (tuned, n1–n3,
m1) precision is 96.1–98.1% and found 93.4–97.0%; on the harshest (high) 79.7% and 76.5%.

## Per setting

| Setting | Joins | Precision | Found | Review 99% | Review 99.9% | Routed sideways |
|---|---|---|---|---|---|---|
| low | 44,420 | 95.7% | 89.5% | 11.5% | 99.9% | 0.5% |
| tuned | 46,626 | 97.5% | 95.7% | 3.5% | 12.4% | 0.6% |
| high | 45,611 | 79.7% | 76.5% | 55.9% | 99.9% | 1.6% |
| n1 | 46,605 | 96.8% | 95.1% | 3.9% | 38.7% | 1.0% |
| n2 | 47,046 | 98.1% | 97.0% | 2.2% | 6.1% | 0.7% |
| n3 | 46,756 | 96.1% | 94.7% | 4.7% | 80.3% | 1.3% |
| m0 | 44,594 | 89.2% | 83.7% | 15.0% | 99.9% | 0.3% |
| m1 | 45,732 | 97.0% | 93.4% | 4.8% | 82.1% | 0.3% |
| m2 | 46,018 | 95.1% | 92.2% | 6.3% | 22.4% | 1.0% |

Every heap was routed as normal feed (all strips are normal feed); 0.2% to 2.0% of a heap's strips
were sent to the sideways pipeline. Next to the dev piles of the same profiles
(`robustness_frozen.md`): n1 96.8% (dev 97.5%), n2 98.1% (98.6%), n3 96.1% (97.2%), and the three
`dev_nmulti` profiles m0–m2 between 89.2% and 97.0% (dev_nmulti pooled 95.2%). The gentlest
setting, low, is below tuned: 89.5% found against 95.7%.

Per heap (precision / found):

| Setting | heap0 | heap1 | heap2 | heap3 |
|---|---|---|---|---|
| low | 95.8 / 90.3 | 96.3 / 87.6 | 94.6 / 89.2 | 96.3 / 90.9 |
| tuned | 97.9 / 96.6 | 96.8 / 94.0 | 97.2 / 95.7 | 97.9 / 96.2 |
| high | 82.2 / 79.1 | 72.2 / 68.5 | 81.5 / 78.4 | 82.3 / 79.3 |
| n1 | 97.7 / 96.4 | 94.8 / 91.3 | 97.0 / 95.8 | 97.7 / 96.5 |
| n2 | 98.4 / 97.3 | 98.0 / 96.9 | 97.6 / 96.7 | 98.4 / 97.4 |
| n3 | 96.9 / 95.5 | 94.7 / 92.8 | 96.1 / 94.8 | 96.8 / 95.6 |
| m0 | 90.6 / 85.6 | 86.2 / 78.9 | 89.0 / 84.1 | 90.8 / 86.0 |
| m1 | 97.7 / 95.3 | 95.2 / 88.0 | 96.8 / 94.5 | 98.0 / 95.6 |
| m2 | 95.4 / 92.7 | 95.4 / 91.9 | 94.3 / 91.6 | 95.4 / 92.5 |

## Per script

Precision / found. Cyrillic and Latin are within one point of each other in every setting.

| Setting | Cyrillic | Latin |
|---|---|---|
| low | 95.3% / 89.6% | 96.1% / 89.4% |
| tuned | 97.3% / 95.6% | 97.6% / 95.8% |
| high | 79.9% / 76.6% | 79.5% / 76.4% |
| n1 | 96.7% / 94.8% | 96.9% / 95.3% |
| n2 | 97.9% / 96.8% | 98.3% / 97.3% |
| n3 | 96.0% / 94.6% | 96.3% / 94.8% |
| m0 | 89.0% / 83.9% | 89.5% / 83.6% |
| m1 | 96.8% / 93.4% | 97.2% / 93.5% |
| m2 | 94.8% / 92.0% | 95.5% / 92.4% |

## Per publisher

Precision / found. The two cities are the easiest; the Energy Agency (AERS, 46 pages) is 2 to 4 points lower than the rest in most settings; the National Assembly (686 of the
895 pages) sets the overall figure.

| Setting | Kragujevac | Niš | AERS | National Assembly |
|---|---|---|---|---|
| low | 97.2% / 92.6% | 97.1% / 92.7% | 92.4% / 86.6% | 95.6% / 88.9% |
| tuned | 98.2% / 96.8% | 98.6% / 97.5% | 94.7% / 93.1% | 97.4% / 95.4% |
| high | 81.4% / 78.7% | 82.1% / 78.6% | 82.0% / 79.0% | 79.0% / 75.8% |
| n1 | 97.6% / 96.1% | 98.2% / 96.7% | 95.2% / 93.5% | 96.6% / 94.8% |
| n2 | 99.0% / 97.4% | 98.9% / 97.9% | 95.8% / 94.3% | 98.1% / 97.1% |
| n3 | 97.5% / 95.9% | 97.5% / 96.0% | 95.0% / 93.7% | 95.9% / 94.4% |
| m0 | 92.3% / 87.3% | 92.9% / 88.5% | 88.0% / 83.1% | 88.4% / 82.7% |
| m1 | 98.0% / 95.4% | 97.6% / 95.0% | 94.7% / 91.1% | 97.0% / 93.2% |
| m2 | 97.0% / 94.8% | 97.0% / 94.3% | 93.5% / 91.2% | 94.8% / 91.7% |

## Why the 99.9% review share is near 100% in low, high and m0

Reaching 99.9% precision leaves room for one wrong join in a thousand among the joins not checked.
In low, high and m0 more than that are wrong among the most confident joins, so nearly everything
has to be checked. The 50 most confident wrong joins of each setting:

| Setting | Lowest confidence among them | Blank edge on one side | Inside one page |
|---|---|---|---|
| low | 0.9995 | 45 | 1 |
| tuned | 0.9898 | 41 | 6 |
| high | 0.9996 | 40 | 4 |
| n1 | 0.9910 | 42 | 7 |
| n2 | 0.9737 | 23 | 22 |
| n3 | 0.9931 | 34 | 12 |
| m0 | 0.9985 | 37 | 4 |
| m1 | 0.9944 | 27 | 23 |
| m2 | 0.9944 | 30 | 18 |

Most of them join a strip whose edge is blank (the margin above or below the text) to a strip
of another page: blank against blank carries no evidence, and in the low and m0 settings, whose
cuts are clean, the solver gives such joins a confidence of 0.999 and more. About a quarter of
the strip edges in these heaps are blank. A review order that puts joins with a blank edge first, or a
calibration that sees the edge's ink, would address this; neither is tried here, since nothing is
tuned on this test.

## Heap1

Heap1 has the lowest precision of the four heaps in 6 of 9 settings and the lowest share found in 7 of 9 (high: 72.2% against about 82%; m1 found 88.0%
against about 95%). It holds one tall page (an Assembly report page of about 13,000 px, cut into
about 300 strips four times the usual length) and is otherwise like the other heaps: the same mix
of publishers, scripts, characters per page and blank edges. The tall page's own joins are as good
as the rest except in high. The missed joins are spread over the heap's pages, not over a few hard
documents.

A diagnostic run after the test, not part of it: m1/heap1 solved again without the strips over
1.5 times the median length (303 of 11,388, chosen by image length alone, without the answer
key). On the heap's other pages, precision rose from 95.2% to 97.6% and found from 87.9% to
95.3%, the level of the other heaps. So the tall page lowers the whole heap: a pile with a
few strips far longer than the rest is a weak point of the pipeline, not of these documents.
Which stage it acts through (edge, contour, re-scoring or the solver's page grouping) is not
yet known. The results above are the blind run, tall page included.

## Running it

The run needed two memory fixes to strip.scale, both in this PR, neither changing what is
computed: the long strips of heap1 are embedded at their own length instead of padding every strip
to them (the edge stage asked for over 40 GB), and pairs with a long strip are scored 16 at a time.
Results on piles without long strips are bit-identical to the frozen code; with long strips, the
raw scores agree to float rounding (2e-7 relative) and the candidate lists are the same. A heap
took about 15 to 27 minutes, one or two at a time on the 48 GB Mac (about 7 hours for the 36).

## Review analyses (3 Nov 2026, after an internal review; not in the written design)

From the existing solutions and answer keys (`fresh_docs/review_analyses.py` ->
`results/fresh_docs_review.json`, `single_page/h2h_final.py` -> `results/h2h_final.json`,
`fresh_docs/near_dups.py` -> `results/fresh_docs_near_dups.json`).

- **Blind to documents, not shredders.** The six random profiles are those of the dev piles the heap
  stages were fitted on; only `low` and `high` were never used for fitting.
- **Two-level intervals** (heaps, then documents within them): all settings 94.0% [93.4, 94.5]
  precision, 90.9% [90.1, 91.6] found. Mean over the six random profiles 95.4% [92.8, 97.2]
  (resampling profiles).
- **Inked vs blank edges.** Joins between two inked edges: 98.4% precision, ECE 0.7% (98.5–99.7% in
  every setting but `high`, 91.7%). Joins with a blank edge (26% of joins): 81.0%, ECE 9.8%. 12% of
  all wrong joins have probability >= 0.99.
- **Heap calibration.** ECE 1.3–2.6% in seven settings, `m0` 7.1%, `high` 13.2%.
- **Review per heap** (the unit a person reviews): 99% precision after a median of 3.9% of a heap's
  joins (0.9–17.3%) in the six settings other than `low`, `m0`, `high`. 99.9% is near 100% in every
  heap of those three; elsewhere 4–27% except one `m2` heap.
- **Direction and orientation.** Requiring them changes precision by at most 0.06 points.
- **Script within the National Assembly:** Cyrillic 92.9% [92.2, 93.6], Latin 94.1% [93.9, 94.3].
- **Near-duplicates:** 7 of 895 pages have 5-gram Jaccard >= 0.5 with an earlier page; without their
  documents precision is 93.95% instead of 93.96%.
- **Feed detector:** every heap processed as normal feed; no strip reached the sideways model (the
  0.2–2% "sideways share" is the detector's per-strip vote, below its routing threshold).
- **Final model vs published, paired per page (seed 0):** D1 +0.9 [-0.1, 2.1] vs SIB18; D2 +3.1
  [1.5, 5.5] (p = 0.002) vs CVPR20 published, +1.3 [-0.5, 3.4] vs CVPR20 re-run under our protocol.
- **Heap 1** is lowest of the four heaps in precision in 6 settings of 9 and in found in 7 (not 8).
  The sheet is one page of 14,317 x 12,863 px (1.2 x 1.1 m), 304 strips. Controls (random removal of
  as many normal strips, `fresh_docs/heap1_controls.py`) are in `results/fresh_docs_heap1_controls.json`
  once run.

## Heap-1 controls (after the test, diagnostic only)

`fresh_docs/heap1_controls.py` → `results/fresh_docs_heap1_controls.json`. Each run is compared with the blind run on
exactly the same strips: those kept, minus the large sheet's, and minus any kept strip whose page neighbour was
removed (such a strip has no true partner on that side; counting it made random removal look like a precision loss).

| Run | Blind precision / found | Control precision / found |
|---|---|---|
| m1 heap 1, large sheet removed (strips > 1.5× median length) | 95.2 / 87.9 | 97.6 / 95.3 |
| high heap 1, large sheet removed | 73.1 / 69.6 | 81.6 / 78.5 |
| m1 heap 1, 303 random normal strips removed, sheet kept (size, same heap) | 95.4 / 87.9 | 95.6 / 87.5 |
| m1 heap 0, 303 random normal strips removed (size, no sheet) | 97.8 / 95.3 | 97.7 / 95.5 |

Removing the large sheet recovers 7–9 points of found; removing as many random strips, on heap 1 itself or on
heap 0, changes found by under half a point. The heap-1 loss comes from the sheet, not from heap size. The size
control for high heap 1 was stopped by the pool's 93% RAM hard stop each time (a heap-1 solve peaks near 20 GB on
top of what macOS keeps in use) and is not part of the result.
