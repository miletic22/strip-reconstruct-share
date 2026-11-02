# Calibration review: findings and recommended fixes

A review of the calibration methods found five problems. Each was re-checked here from files
that already exist (`runs/scale/*.npz`, `*_solution.json`, the EdgeNet caches); nothing was
re-solved or refitted. Items 1 and 5 are fixed in their own pull requests. Items 2–4 are
reported here. Their fixes change frozen models or the inputs of frozen results, so they are
left to the author.

Reliability tables below: predicted probability bin → mean predicted p, share that are true
joins. "Dev" = `sr_devpile_normal_v2` / `sr_devpile_sideways`, "test" = `sr_pile_normal_v2`
/ `sr_pile_sideways`. Pairs are the shortlisted (view, candidate) entries of each npz. A pair
is true if the candidate is the view's true successor, orientation included.

## 1. The pile join confidence is not a probability (fixed: miletic22/strip-reconstruct-share#18)

The margin sigmoid has ECE 18.7% (normal test), 8.2% (sideways) and 6.5% (mixed). It is
under-confident, and every wrong join on the normal test pile scored below 0.1. A Platt map
fitted on the dev piles brings ECE to 0.5% / 0.7% / 2.6%. In the least confident tenth of
joins it is still over-confident by 5–9 points (27 on the mixed pile). The docs now call the
pile score a review rank. Details: `model1_reassembly/docs/pile_join_calibration.md`.

## 2. EdgeNet log-odds do not transfer from the calibration set size to pile size

**Re-checked: true for normal feed; the sideways pile errs the other way.**
`strip.deep.calibrate` fits on sets of about 620 strips, with `pi` = 0.00098 for the v1 files.
That base rate blends the synthetic sets with S-CDIP, which is weighted equally.
`strip.scale` (`scale.py:160-161`) removes `logit(pi)` and adds `logit(1/(m-1))` for
m ≈ 17,000–21,000 views. Three of the four calibration features (`margin_row`, `margin_col`,
`row_z`, `compat.py:48-73`) are relative to a row's other candidates, and their distribution
changes with m. Replacing the prior does not correct that.

Shortlist log-odds (`*_sparse.npz`), dev piles:

| Bin | Normal: mean p → true | Sideways: mean p → true |
|---|---|---|
| 0.05–0.1 | 0.071 → 0.427 | 0.071 → 0.084 |
| 0.1–0.3 | 0.182 → 0.640 | 0.180 → 0.104 |
| 0.3–0.5 | 0.398 → 0.816 | 0.391 → 0.121 |
| 0.5–0.7 | 0.605 → 0.855 | 0.596 → 0.197 |
| 0.9–0.99 | 0.959 → 0.990 | 0.957 → 0.359 |
| ≥ 0.99 | 0.999 → 1.000 | 0.999 → 0.826 |
| Top candidate per view: mean p vs right | 0.574 vs 0.740 | 0.176 vs 0.237 |

The reviewer's numbers for normal feed are confirmed (0.07 / 0.18 / 0.40 → 43% / 64% / 82%).
The sideways pile, with the sideways EdgeNet and `calibration_s0_sidewaysonly.json`, is
over-confident above 0.05. A Platt refit of these log-odds on half the dev pages
(page-disjoint, 5 splits) needs slope 1.18 and intercept +2.45 (normal), and slope 0.50 and
intercept −1.71 (sideways). Neither file transfers.

**Effect on frozen results: small.** The shortlist log-odds feed the contour step and then the
re-scorer as one feature, and the re-scorer is fitted on the dev pile, so it learns their
scale. The break cost is a percentile of the views' best candidate log-odds, so a monotone
change does not move it.

**Recommended fix.** Do not describe the `strip.scale` output as calibrated log-odds at pile
size. If calibrated log-odds are needed there, fit the size correction on a dev pile instead of
swapping the prior: a Platt refit of `val` on the dev pile, per feed and per EdgeNet. This
changes the inputs of the frozen pile pipeline, so it needs a new freeze and a new test run.

## 3. The re-scorer (GBM) is fitted in-sample on the dev pile and is over-confident on test

**Re-checked: true; the in-sample fit matters more than the input shift.** Contour top-1
before re-scoring (`*_contour.npz`; share of true contacts whose top candidate is right):

| | Inked | One blank | Both blank |
|---|---|---|---|
| Normal dev / test | 0.975 / 0.965 | 0.628 / 0.618 | 0.670 / 0.666 |
| Sideways dev / test | 0.615 / 0.736 | 0.306 / 0.520 | 0.324 / 0.506 |

The reviewer's 0.615 / 0.736 is the sideways inked row. The sideways dev pile also has more
blank strips (21% of contacts both blank, against 15% on test). The normal-feed inputs barely
differ between dev and test. Re-scorer output (`*_rerank9.npz` dev, `*_rerank.npz` /
`*_rerank9.npz` test):

| Bin | Normal dev (in-sample) | Normal test | Sideways dev (in-sample) | Sideways test |
|---|---|---|---|---|
| 0.1–0.3 | 0.175 → 0.133 | 0.174 → 0.151 | 0.165 → 0.246 | 0.170 → 0.165 |
| 0.3–0.5 | 0.395 → 0.589 | 0.394 → 0.296 | 0.394 → 0.401 | 0.390 → 0.344 |
| 0.5–0.7 | 0.590 → 0.724 | 0.598 → 0.475 | 0.585 → 0.615 | 0.583 → 0.578 |
| 0.7–0.9 | 0.812 → 0.937 | 0.822 → 0.691 | 0.808 → 0.801 | 0.823 → 0.722 |
| 0.9–0.99 | 0.960 → 0.994 | 0.963 → 0.918 | 0.972 → 0.984 | 0.973 → 0.970 |

On normal feed the re-scorer is under-confident in-sample and over-confident on test in the
middle bins (0.39 → 30%, 0.60 → 47%, 0.82 → 69%), although its inputs are distributed alike.
On sideways the test reliability is close, except 0.82 → 72%. The likely cause is the in-sample
fit: the model applied to test was refitted on all dev pages, and the dev numbers used to
choose settings, including the join calibration in item 1, come from that in-sample fit.

**Recommended fix.** Cross-fit the re-scorer on the dev pile: K page-disjoint folds, each
fold's pairs scored by a model fitted on the other folds. Use those out-of-fold scores for
every choice made on dev (break percentile, grouping, join calibration). The shipped model can
stay the all-pages fit. To match the sideways test pile, the next sideways dev pile should be
built with the test pile's blank share. Both need new dev solves and a new freeze.

## 4. The pile contour calibration is fitted without flips on sideways train2, but applied with flips and to normal feed

**Re-checked from the code and the dev piles: true.** `pile_contour.py:90-106` (`fit_train2`)
scans `runs/deep/sr_train_sideways_v2` (12,679 strips, sideways, `scan(..., flips=False)`).
`main` applies the logistic with `scan(..., flips=True)` (two views per strip) to every pile,
including normal feed (`solve_pile.py` runs `pile_contour.py` for both feeds). The margin and
z features depend on how many candidates compete. Flips double them and add each strip's
turned view as a rival, and normal-feed cut contours are a different population. After the
contour LLR is added (`*_contour.npz`, dev piles):

| Bin | Normal dev | Sideways dev |
|---|---|---|
| 0.05–0.1 | 0.071 → 0.427 | 0.071 → 0.312 |
| 0.1–0.3 | 0.185 → 0.798 | 0.183 → 0.425 |
| 0.3–0.5 | 0.395 → 0.901 | 0.394 → 0.506 |
| 0.7–0.9 | 0.813 → 0.978 | 0.808 → 0.647 |
| 0.9–0.99 | 0.962 → 0.992 | 0.957 → 0.734 |
| Page-disjoint Platt refit: slope, intercept | 0.64, +0.78 | 0.27, −0.80 |

A slope well below 1 means the combined log-odds are far too spread. In the sideways dev pile,
a pair scored 0.96 is a true join 73% of the time. Part of this is item 2's shortlist
log-odds, and part may be that edge and contour evidence are not independent, so adding the
two LLRs counts shared evidence twice. These files cannot separate the causes.

**Effect on frozen results: limited, as in item 2.** The re-scorer takes these values as
features and is fitted on the dev pile.

**Recommended fix.** Fit the contour logistic on views with flips (`scan(..., True)`), once per
feed: sideways on train2, normal feed on a normal-feed training pile. Then check the combined
edge + contour log-odds on the dev pile, or fit edge and contour jointly there instead of
adding them. This replaces `models/scale/pile_contour_cal.json` and changes every re-scorer
input, so it needs refitted re-scorers and a new freeze.

## 5. Calibration "held-out" pages overlap the fit pages (fixed: miletic22/strip-reconstruct-share#24)

`calibrate.py` drew each of its six sets by an independent permutation of all validation
pages. 10 of 57 distinct held-out pages (18%, v1 files) and 13 of 34 (38%, sideways) were also
in the fit sets, as were all 15 v1 held-out documents and 16 of 19 sideways ones. The code now
splits the validation documents once into disjoint fit and held-out halves. The shipped
calibration files were not refitted, so their `heldout` numbers stay optimistic.

## Summary for the author

| Item | Confirmed | Fixed here | Needs a refit or new freeze |
|---|---|---|---|
| 1 Pile join confidence | yes | Platt map fitted on dev; docs call it a review rank | out-of-sample dev margins for a per-join probability |
| 2 EdgeNet log-odds at pile size | normal: under-confident; sideways: over-confident | no | size correction fitted on dev piles |
| 3 Re-scorer in-sample | yes (normal: over-confident on test) | no | cross-fitted dev scores; sideways dev pile with the test blank share |
| 4 Contour calibration | yes | no | refit with flips, per feed |
| 5 Held-out overlap | yes (18% / 38% of pages, nearly all documents) | code | refit the EdgeNet calibrations |
