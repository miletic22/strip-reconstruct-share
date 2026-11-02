# Answers to the audit's open questions (Model 1)

The independent audit of `strip-reconstruct-share` @ `9a2ff1f` ends with ten open questions
(section 11). This file answers them for Model 1, strip reassembly. Model 2 parts are answered
separately.

Each answer gives the file and key that hold the number and the command that prints it. Paths
under `runs/`, `data/` and `models/deep/` without a `model1_reassembly/` prefix are in the
development checkout or the data release, not in this repository. New files shipped with this
answer:

| File | What it holds |
|---|---|
| `model1_reassembly/results/cache_documents.json` | the source documents in every EdgeNet training cache, which of them are held out, and their overlap with the test split (Q1) |
| `model1_reassembly/results/pile_solutions/*.json.gz` | the four `solution.json` files behind the three test-pile results (Q4) |
| `model1_reassembly/results/pile_margin_calibration.json` | ECE, Brier, AUC and reliability bins of the per-join confidence on the three test piles (Q5) |
| `model1_reassembly/results/pile_orientation.json` | strict neighbour accuracy and flip accuracy on the three test piles (Q9) |
| `model1_reassembly/results/pile_time_limit.json` | the sideways test pile re-solved at LKH time limits of 5, 20 and 60 s (Q3) |
| `model1_reassembly/audit/*.py` | the scripts that write these files |

All Serbian sets are simulated shreds.

## Q1. Which documents are in the EdgeNet caches, and is any test document among them?

**No test document is in any cache.**

`model1_reassembly/audit/cache_documents.py` reads `runs/deep/cache/<name>/index.json` (one entry
per cached page, with its `doc`) and compares documents with `data/sr_gov_pdfs/train` and
`data/sr_gov_pdfs/test`. A document is the PDF stem without its `_pN` page suffix.

```bash
uv run python model1_reassembly/audit/cache_documents.py --root . --out model1_reassembly/results/cache_documents.json
```

| Cache | Pages | Documents | Held out (pages) | In test split | Not in train split |
|---|---|---|---|---|---|
| `sr_v1` | 1,406 | 60 | 7 (188) | 0 | 0 |
| `sr_v2` | 1,844 | 90 | 8 (160) | 0 | 0 |
| `sr_v3` | 3,039 | 211 | 20 (304) | 0 | 0 |
| `sr_v4` | 3,023 | 211 | 20 (304) | 0 | 0 |
| `sr_sideways` | 2,016 | 211 | 20 (201) | 0 | 0 |
| `sr_sideways_only` | 1,030 | 207 | 20 (97) | 0 | 0 |

- The test split has 25 documents and the train split 211; they share none (`test_docs`,
  `train_docs`, `train_test_overlap`).
- `sr_v1` and `sr_v2` have no document in common, so `edgenet_s0.pt` saw 150 documents. 15 of
  them (348 pages) are held out by `sha1(doc) % 1000 / 1000 < 0.12`, which leaves 135 documents
  and 2,902 pages for training. These are the numbers in `model1_reassembly/TRAINING.md`.
- A cached page is either a page of a PDF (`kind: pdf`) or the document's text re-laid out
  (`kind: relayout`, `src` = the document id). The PDF pages of `sr_v2` were read from a
  temporary folder (`/private/tmp/.../sr_new/`, since deleted). All 206 of those file names
  are in `data/sr_gov_pdfs/train` today.
- `sr_sideways_only` has 207 documents, not 211: it keeps only the pages that were fed sideways
  in `sr_sideways`, and four documents had none.

The audit's other point stands: the `bands` options used to build `sr_v1` and `sr_v2` were not
recorded. What was cached is now listed; how it was cut is not.

## Q2. Which compat files produced `posterior_learned.json` and `review_*.npz`, and why does the temperature grid differ from the code?

**Seed 0 (`edgenet_s0.pt`), no mirror TTA, calibration `calibration_s0.json`, for D1, D2, D3 and
the two Serbian test sets. The Serbian dev set `sr_dev_4mm` was scored later, with TTA on.** The
grid in the file was passed through `TEMPS_OVERRIDE`; the default in the code was never updated.

Evidence, from file times in `runs/`, the git history of the development checkout and the
session transcripts (times are local, UTC−7, on 28 October 2026):

| Time | Step | Source |
|---|---|---|
| 14:06–14:15 | Raw EdgeNet scores for D1, D2, D3 and the Serbian 4 mm / 5.8 mm test sets: `strip.deep.compat <set> runs/deep/s0/<name>_raw.npz --edgenet models/deep/edgenet_s0.pt --calibration /nonexistent` | `runs/deep/s0/*_raw.npz` times; transcript |
| 14:18 | Commit `f97573d`: `compat.py` has no test-time augmentation yet | `git show f97573d:src/strip/deep/compat.py` |
| 14:21 | `models/deep/calibration_s0.json` written (see Q6) | file time; transcript |
| 14:22 | `runs/compat/{s_marques,s_isri_ocr,s_cdip,sr_test_4mm,sr_test_5.8mm}.npz` written by `strip.deep.compat x runs/compat/<name>.npz --recalibrate runs/deep/s0/<name>_raw.npz --calibration models/deep/calibration_s0.json` | file times; transcript |
| 14:44 | Mirror TTA first written into `compat.py`; committed at 15:08 in `a4e7cd9` with TTA on by default | transcript; `git show a4e7cd9` |
| 14:41–14:46 | `TEMPS_OVERRIDE="1.0,0.5,0.25,0.12,0.06" python -u scripts/global_solve/posterior_learned.py`; D3 picks T* = 0.5 | `runs/global_solve/posterior_learned.log`; transcript |
| 15:11 | `posterior_learned.py --add sr_test_4mm sr_test_5.8mm` (T* not refitted) | transcript |
| 15:27–15:30 | `strip.deep.compat runs/deep/sr_dev_4mm runs/compat/sr_dev_4mm.npz --edgenet models/deep/edgenet_s0.pt --calibration models/deep/calibration_s0.json`, no `--no-tta`, so TTA on | `runs/compat/sr_dev_4mm.npz` time; transcript |
| 15:31 | `posterior_learned.py --add sr_dev_4mm`; `posterior_learned.json` final | file time; transcript |
| 15:31–15:33 | `review_queue.py` writes `runs/global_solve/review_*.npz` and `review_queue.json`, reading T* = 0.5 from `posterior_learned.json` | file times; `review_queue.py:14` |

`runs/compat/s_*.npz` and `sr_test_*.npz` have not been rewritten since 14:22. The shipped
`posterior_learned.json` is byte-identical to `runs/global_solve/posterior_learned.json`, and its
D3 ECE per temperature (1.0: 0.040, 0.5: 0.0315, 0.25: 0.0495, 0.12: 0.0572, 0.06: 0.0668) is the
line printed in `posterior_learned.log`. Recomputing the D2 margins from
`runs/compat/s_isri_ocr.npz` reproduces `review_s_isri_ocr.npz` exactly (485 joins, largest
difference 0.0, same right/wrong labels):

```bash
uv run python model1_reassembly/audit/review_provenance.py s_isri_ocr data/s_isri_ocr runs/compat/s_isri_ocr.npz runs/global_solve/review_s_isri_ocr.npz
```

**Why the grid differs.** The first default grid was `[2.0, 1.4, 1.0, 0.7, 0.5]`. ECE on D3 was
still falling at 0.5, so the default became `[0.5, 0.35, 0.25, 0.18, 0.12]` (the comment at
`posterior_learned.py:19`), and that run chose T = 0.18 (commit `f97573d`: "MCMC temperature
0.18 for learned log-odds, chosen on D3"). A fix to `_int_costs` in `strip.global_solve` (a fixed
50 log-odds window had flattened 99.97% of the learned matrix, so the TSP had silently matched
greedy) then changed every per-page order. The re-run script passed
`TEMPS_OVERRIDE="1.0,0.5,0.25,0.12,0.06"`, and on the new orders D3 chose 0.5. The code default
and the `review_queue.py` docstring ("0.18") were left as they were. `review_queue.py` itself
reads T from the JSON, so its outputs use 0.5.

To reproduce `posterior_learned.json` the grid must be passed:

```bash
TEMPS_OVERRIDE=1.0,0.5,0.25,0.12,0.06 uv run python model1_reassembly/solver_studies/posterior_learned.py
uv run python model1_reassembly/solver_studies/posterior_learned.py --add sr_test_4mm sr_test_5.8mm
uv run python model1_reassembly/solver_studies/posterior_learned.py --add sr_dev_4mm
```

Two consequences for the documents:
- The ECE 1.8% / 1.5% and the review shares 41% / 36% / 26% are for seed 0 **without** TTA and
  with `calibration_s0.json`, not with `calibration_s0tta.json` as the D1/D2 accuracy
  (97.8 / 97.6, three seeds, TTA) is.
- The review rule was chosen on a pool of D3 (no TTA) and `sr_dev_4mm` (TTA). Both are
  development sets, so the choice did not see test data, but the two halves of the pool were
  scored differently.

## Q3. How sensitive are the pile results to the LKH time limit?

**Very little for the headline numbers, which move by 0.04 points at most. The review share moves
by up to 1.1 points, inside its interval. The solution itself is not reproducible bit for bit,
even at the frozen limit on the same machine.**

`run_pile.py` hard-codes `time_limit=20` in its `Settings` (line 83).
`model1_reassembly/audit/time_limit.py` re-runs step 6 of the sideways test pile (the solve, from
the existing `runs/scale/sr_pile_sideways_rerank9.npz`) with only that value replaced. It also
counts how often the greedy safety net in `tsp_paths` beat the LKH tour. `run_pile.py` itself is
not changed, and the outputs went to a new folder. The three runs went through `tools/run_pool.py`
one after another, on the same M-series laptop that made the frozen result (31 Oct, 19:41):

```bash
uv run python model1_reassembly/audit/time_limit.py 5 data/sr_pile_sideways runs/scale/sr_pile_sideways_rerank9.npz <dir>/side_t5.json 3508 2 15 -1
# the same with 20 and 60, then:
uv run python model1_reassembly/audit/time_limit_summary.py data/sr_pile_sideways frozen=runs/scale/sr_pile_sideways_frozen4.json \
    20=<dir>/side_t20.json 5=<dir>/side_t5.json 60=<dir>/side_t60.json --out model1_reassembly/results/pile_time_limit.json
```

| Run | Joins found (95%) | Joins right (95%) | Review for 99.9% (95%) | Strict | Solve time | Greedy beat LKH | Joins not in frozen solution |
|---|---|---|---|---|---|---|---|
| frozen, 20 s (shipped) | 0.9262 (0.9213–0.9309) | 0.9835 (0.9812–0.9856) | 0.115 (0.103–0.136) | 0.4675 | 189 s | – | – |
| 20 s, re-run | 0.9263 (0.9214–0.9310) | 0.9836 (0.9813–0.9857) | 0.112 (0.102–0.132) | 0.4671 | 191 s | 2 of 10 | 117 |
| 5 s | 0.9259 (0.9210–0.9306) | 0.9836 (0.9815–0.9857) | 0.123 (0.109–0.141) | 0.4533 | 64 s | 7 of 10 | 2,338 |
| 60 s | 0.9259 (0.9210–0.9307) | 0.9834 (0.9812–0.9854) | 0.117 (0.107–0.135) | 0.4452 | 496 s | 2 of 10 | 867 |

Intervals are from `pile_ci.py` on each solution. Each of the 12,836 joins is counted once.

- The pile is solved as 10 generalised-TSP clusters of up to 666 views. At 5 s, 9 of the 10
  solves used their whole budget; at 20 s, 8; at 60 s, 7 (`seconds` in `pile_time_limit.json`).
  At 5 s the greedy cover beat LKH in 7 clusters, against 2 at 20 s and 60 s. The safety net
  keeps the result from getting worse than greedy, which is why joins found barely moves. A
  5 s budget stands in for a machine about four times slower.
- **The frozen 20 s run does not reproduce exactly**: the same command on the same machine gives
  117 joins (0.9%) that are not in the frozen solution. LKH stops on wall-clock time, so how far it
  gets depends on the machine's load. The metrics agree to the fourth decimal.
- Strict accuracy moves the most (0.445–0.468), because which way up each chain comes out is not
  decided (Q9). It is not a quality signal.
- Review for 99.9% is the most sensitive measure (11.2–12.3%). It depends on the rank of the last
  few wrong joins (audit, section 8), but every value stays inside the frozen interval.

So the headline pile numbers do not depend on the 20 s choice or on machine speed within a
factor of three either way. The exact join list and the review share do. Only the sideways pile
was re-run; the normal and mixed piles use the same solver and limit.

## Q4. Are the test-pile `solution.json` files shipped?

**They are now**, gzipped, in `model1_reassembly/results/pile_solutions/`. `pile_ci.py`
reproduces every shipped interval from them, to the last digit.

| Result | Solution file (development checkout) | Shipped as | SHA-256 of the uncompressed file |
|---|---|---|---|
| `pile_normal_v2_test.json` | `runs/scale/sr_pile_normal_v2_frozen_solution.json` | `pile_normal_v2_solution.json.gz` | `bd506aea5869c36c643ed21c688b3f86e73fdd0bf3e562ae6ea2101c3d0505ed` |
| `pile_sideways_test.json` | `runs/scale/sr_pile_sideways_frozen4_solution.json` | `pile_sideways_solution.json.gz` | `86a31548d55dfd68eb39980400db0b2d001534300e28d3253be1826c43377010` |
| `pile_mixed_v2_test.json` | `runs/scale/mixed_v2/mixed_v2_normal_solution.json` | `pile_mixed_v2_normal_solution.json.gz` | `f32dd199d6efee18465e25843d03958d2d48998c1250be3c581af95009602fe3` |
| (same) | `runs/scale/mixed_v2/mixed_v2_sideways_solution.json` | `pile_mixed_v2_sideways_solution.json.gz` | `c99479f56ede998f1586cf80bad07d280e5eac2becdea7e85c1b02207a490bca` |

Which run each belongs to: each shipped `pile_*_test.json` is byte-identical to the run's own
output (`runs/scale/sr_pile_normal_v2_frozen.json`, `runs/scale/sr_pile_sideways_frozen4.json`,
`runs/scale/mixed_v2/result.json`), and `run_pile.py` writes the solution beside it under the same
stem.

`pile_ci.py` reads plain JSON, so unpack first (the piles themselves are in the data release):

```bash
gunzip -k model1_reassembly/results/pile_solutions/*.gz
uv run python model1_reassembly/large_piles/pile_ci.py data/sr_pile_normal_v2 model1_reassembly/results/pile_solutions/pile_normal_v2_solution.json
uv run python model1_reassembly/large_piles/pile_ci.py data/sr_pile_sideways model1_reassembly/results/pile_solutions/pile_sideways_solution.json
uv run python model1_reassembly/large_piles/pile_ci.py data/sr_pile_mixed_v2 model1_reassembly/results/pile_solutions/pile_mixed_v2_normal_solution.json model1_reassembly/results/pile_solutions/pile_mixed_v2_sideways_solution.json
```

Output, identical to `pile_*_ci95.json`:

| Pile | Joins | Joins found | Joins right | Review for 99.9% |
|---|---|---|---|---|
| normal | 10,219 | 0.9611 (0.9562–0.9656) | 0.9848 (0.9819–0.9874) | 0.0421 (0.0343–0.0537) |
| sideways | 12,836 | 0.9262 (0.9213–0.9309) | 0.9835 (0.9812–0.9856) | 0.115 (0.1032–0.1357) |
| mixed | 11,356 | 0.9077 (0.8994–0.9152) | 0.9657 (0.9609–0.9703) | 0.1342 (0.1098–0.1562) |

## Q5. How well calibrated is the per-join confidence in the piles?

**It is not calibrated, and the documents should not call it a probability.** It is a good
ranking score: AUC 0.94–0.99.

The confidence in a pile `solution.json` is the margin sigmoid of
`strip.global_solve.join_confidence` (`run_pile.py`, `confidence="margin"`): the sigmoid of the
join's log-odds minus the best alternative's. Nothing fits it to observed accuracy.
`model1_reassembly/audit/margin_calibration.py` scores it against the ground truth, with the
10 equal bins of `posterior_learned.py` and 95% intervals from resampling pages:

```bash
uv run python model1_reassembly/audit/margin_calibration.py \
    --pile normal data/sr_pile_normal_v2 model1_reassembly/results/pile_solutions/pile_normal_v2_solution.json.gz \
    --pile sideways data/sr_pile_sideways model1_reassembly/results/pile_solutions/pile_sideways_solution.json.gz \
    --pile mixed data/sr_pile_mixed_v2 model1_reassembly/results/pile_solutions/pile_mixed_v2_normal_solution.json.gz \
                model1_reassembly/results/pile_solutions/pile_mixed_v2_sideways_solution.json.gz \
    --out model1_reassembly/results/pile_margin_calibration.json
```

A join is right under the rule of `pile_ci.py` (neighbours on one page, either order), so the
accuracies match the "joins right" column above.

| Pile | Joins | Accuracy | Mean confidence | ECE (95%) | Brier | AUC (95%) |
|---|---|---|---|---|---|---|
| normal | 10,219 | 0.985 | 0.798 | **0.187** (0.177–0.197) | 0.098 | 0.985 (0.982–0.988) |
| sideways | 12,836 | 0.984 | 0.902 | **0.082** (0.077–0.087) | 0.076 | 0.943 (0.930–0.952) |
| mixed | 11,356 | 0.966 | 0.901 | **0.065** (0.059–0.071) | 0.060 | 0.955 (0.947–0.962) |

Reliability (`bins` in the JSON; n = joins, conf = mean confidence, acc = share right):

| Bin | normal n / conf / acc | sideways n / conf / acc | mixed n / conf / acc |
|---|---|---|---|
| 0.0–0.1 | 841 / 0.016 / 0.816 | 968 / 0.006 / 0.868 | 771 / 0.008 / 0.681 |
| 0.1–0.2 | 127 / 0.140 / 1.000 | 65 / 0.142 / 0.754 | 67 / 0.147 / 0.701 |
| 0.2–0.3 | 45 / 0.249 / 1.000 | 42 / 0.259 / 0.786 | 43 / 0.252 / 0.791 |
| 0.3–0.4 | 39 / 0.352 / 1.000 | 41 / 0.353 / 0.902 | 53 / 0.354 / 0.755 |
| 0.4–0.5 | 82 / 0.458 / 1.000 | 51 / 0.456 / 0.725 | 69 / 0.453 / 0.826 |
| 0.5–0.6 | 192 / 0.559 / 1.000 | 86 / 0.552 / 0.907 | 88 / 0.548 / 0.636 |
| 0.6–0.7 | 369 / 0.645 / 1.000 | 110 / 0.647 / 0.891 | 97 / 0.656 / 0.722 |
| 0.7–0.8 | 387 / 0.748 / 1.000 | 33 / 0.752 / 0.939 | 59 / 0.747 / 0.915 |
| 0.8–0.9 | 1,912 / 0.871 / 1.000 | 99 / 0.863 / 0.919 | 120 / 0.860 / 0.908 |
| 0.9–1.0 | 6,225 / 0.926 / 1.000 | 11,341 / 0.995 / 0.999 | 9,989 / 0.990 / 0.998 |

What this shows:
- The score is far too low almost everywhere. Joins scored below 0.1 are right 68–87% of the
  time. On the normal pile every join scored 0.1 or more is right (9,378 joins), yet the mean
  score of those joins is 0.87.
- On the normal pile no join scores 0.99 or more. A reader told that the number is a probability
  would distrust joins that are in fact all right.
- On the sideways and mixed piles, joins scored 0.99 or more are right 99.99% and 99.96% of the
  time (1 wrong of 9,810; 2 wrong of 5,049), but the one join scored 0.999 or more on each pile
  is wrong (`conf_ge_0.999`).
- The ranking is good, which is what the review queue needs: AUC 0.985 / 0.943 / 0.955, and the
  review shares of Q4 come from this order.

So in the piles the per-join number is a review score, not a probability. The calibrated
quantity (MCMC join marginals, ECE 1.8% / 1.5% on D1 / D2) exists only on single pages
(`posterior_learned.json`), and even there its AUC on D1 is 0.67. Wording such as "a probability
per join" (`README.md:12`, `:48`; `model1_reassembly/README.md:14`, `:76`;
`model1_reassembly/MODEL_CARD.md:38`) should say "a confidence score per join, used to order the
review", unless a calibration is fitted for piles. Such a calibration, fitted on dev piles
only, is proposed in miletic22/strip-reconstruct-share#18 (`model1_reassembly/docs/pile_join_calibration.md`).

The same raw numbers were computed independently in that work. Normal and mixed agree exactly.
On the sideways pile its ECE is 0.0816 with accuracy 0.9834, against 0.0817 and 0.9835 here: one
join differs, because it uses `run_pile.py`'s orientation-aware rule for a right join, where this
file uses the unordered pair of `pile_ci.py`.

## Q6. How was `calibration_s0.json` made, and does it differ from `calibration_s0tta.json` only by TTA?

**Yes, only by mirror TTA.** The command was found in the session transcript (subagent run,
28 October 2026, 14:20 local):

```bash
uv run python -m strip.deep.calibrate --cache runs/deep/cache/sr_v1 runs/deep/cache/sr_v2 \
    --edgenet models/deep/edgenet_s0.pt --dev data/s_cdip runs/deep/s0/s_cdip_raw.npz \
    --out models/deep/calibration_s0.json
```

At that time `compat.py` and `calibrate.py` had no mirror TTA (it was first written into `compat.py` at 14:44 and
committed in `a4e7cd9` at 15:08), and the D3 raw scores `runs/deep/s0/s_cdip_raw.npz` (14:06) were
computed without it. `calibration_s0tta.json` is the same command run after TTA existed, with
`runs/deep/s0tta/s_cdip_raw.npz` (`model1_reassembly/TRAINING.md`, section 2).

A direct check: on 28 October at 18:42 the same calibration was re-run with TTA switched off
explicitly (`strip.deep.compat ... --no-tta`, then `strip.deep.calibrate ... --no-tta`, output
`runs/v2/v1_notta/calibration.json`). That file is byte-identical to
`models/deep/calibration_s0.json` (`cmp` reports no difference). The shipped
`models/deep/calibration_s0.json` and `calibration_s0tta.json` are byte-identical to
`models/deep/calibration_s0.json` and `runs/deep/s0tta/calibration.json` in the development
checkout. So `calibration_s0.json` is reproducible as:

```bash
uv run python -m strip.deep.compat data/s_cdip runs/deep/s0/s_cdip_raw.npz --edgenet models/deep/edgenet_s0.pt --calibration none --no-tta
uv run python -m strip.deep.calibrate --cache runs/deep/cache/sr_v1 runs/deep/cache/sr_v2 \
    --edgenet models/deep/edgenet_s0.pt --dev data/s_cdip runs/deep/s0/s_cdip_raw.npz \
    --out models/deep/calibration_s0.json --no-tta
```

Both files have the same settings (`pages_per_set` 20, `sets` 6, `val_docs` 15, the same D3 dev
pairs). They differ in the raw-score statistics (`edge.mu` of the score 1149.5 vs 1153.0) and so
in the fitted weights (`edge.w` = −0.27, 6.15, 5.82, 0.67 without TTA; 0.46, 1.78, 1.76, 0.86
with). They are not interchangeable: each fits its own score. The ⚠ in `TRAINING.md` ("its exact
command was not recorded") can be replaced by the commands above.

## Q7. The three protocol deviations, and how many times each test set was evaluated

**The three deviations**, `paper/full/en_appendix.tex`, section "Deviations from the Protocol"
(line 32), in full:

> The protocol was not followed strictly in three respects. First, the review rule was amended
> after a first evaluation of every candidate rule on every set, held-out ones included: the
> amendment moved the choice from rank average (chosen on D3 at 99% precision) to the score
> margin (chosen at 99.9% on a pool of D3 and a Serbian set simulated from training-side pages),
> which is also the best rule on the held-out sets; we report both (Section E). Second, the
> duplex blank-back rule was added after test results showed blank backs adding noise; its
> thresholds and the side weights were then chosen on a development set. Third, retrained edge
> models were also scored on the test sets during development. The orientation-estimated
> evaluation on D1–D3 that the protocol lists was not run.

The same paragraph also says that later components (duplex weights and blank threshold, junk
rule) were tuned on simulated development sets. A fourth departure is recorded in
`model1_reassembly/docs/sideways_frozen.md` (line 40): the feed detector was run once on all
three sideways test sets, test set B included, before that freeze was written. It reported
strip-level detector accuracy only and informed no setting.

**Evaluations per test set**, from the frozen-settings files and the result files in `runs/`:

| Test set | Runs on it | Evidence |
|---|---|---|
| Sideways pile `sr_pile_sideways` | 4 freezes, 5 scored solutions: the first run scored edge-only and edge + edge-shape (03:14 and 03:20, 31 Oct), then freeze 1 (11:41), freeze 2 (14:05), freeze 3 (19:41, shipped) | `sideways_pile_frozen.md` (freezes 1–3, "before the second / third / fourth test run"); `sideways_results.md` lines 110, 156, 194, 223; `runs/scale/sr_pile_sideways_{edge,contour,frozen2,frozen3,frozen4}.json` |
| Normal pile `sr_pile_normal_v2` | 2: the frozen pipeline (shipped) and, for comparison, the old pipeline | `normal_pile_v2_frozen.md` lines 46–60; `runs/scale/sr_pile_normal_v2_{frozen,old}.json` |
| Mixed pile `sr_pile_mixed_v2` | 1, plus 1 oracle-routing run | `mixed_pile_results.md`; `runs/scale/mixed_v2/`, `runs/scale/mixed_v2_oracle/` |
| Sideways single page, test set B | 1 reconstruction run (30 Oct) and 1 earlier feed-detector run | `sideways_results.md` line 3; `sideways_frozen.md` line 40 |
| Sideways single page, test set C | 1 (31 Oct) | `sideways_results.md` line 73 |
| Serbian simulated test pages (`sr_test_4mm`, `sr_test_5.8mm`, `shred_sr_test*`) | scored with several edge models during development (deviation 3): 7 compat files for `sr_test_4mm*` / `sr_test_5.8mm` and 11 for `shred_sr_test*` in `runs/compat/` | `ls runs/compat \| grep -cE "^sr_test_"`, `ls runs/compat \| grep -cE "^shred_sr_test"` |
| D1, D2 (third-party, real) | scored by seed 0 without TTA, seed 0 with TTA, seeds 1–2, and retrained models (`runs/deep/s0`, `s0tta`, `s0tta_repro`, `s0tta_v2`, `s0tta_v2ft`, `s1tta`, `s2tta`) | `runs/deep/` |

`docs/RESULTS.md` says "the sideways pile was run four times"; counting result files it was four
freezes with five scored solutions, because the first run scored two configurations.

## Q8. Was `pile_contour_cal.json` fitted on train2?

**Yes.** `models/scale/pile_contour_cal.json` stores `train2_top1_pooled = 0.7469`, the key that
only `pile_contour.fit_train2` writes (`pile_contour.py:106`). It is byte-identical to
`runs/scale/pile_contour_cal.json` (31 Oct, 03:03:51). The log of that run,
`runs/scale/pile_contour.log`, first scans 12,679 rows, which is the number of strips in
`runs/deep/sr_train_sideways_v2` (`TRAIN2`, `pile_contour.py:27`; its `ground_truth.json` has
12,679 pieces), then prints `contour calibration (train2): ... 0.7469249939705764` and only then
scans the 27,646 views of the sideways test pile. The lazy fit at `pile_contour.py:116-118` always
fits on `TRAIN2`, whatever pile is passed, so it cannot have been fitted on another pile; it ran
once, on the first test-pile run, and the file was then frozen.

## Q9. `strict_neighbor_acc` and `flip_accuracy` on the piles

`model1_reassembly/audit/orientation.py` runs `strip.evaluate.evaluate` on the shipped solutions
(`pile_orientation.json`). The `strict` value in `pile_*_test.json` is the same measure.

```bash
uv run python model1_reassembly/audit/orientation.py \
    --pile normal data/sr_pile_normal_v2 model1_reassembly/results/pile_solutions/pile_normal_v2_solution.json.gz \
    --pile sideways data/sr_pile_sideways model1_reassembly/results/pile_solutions/pile_sideways_solution.json.gz \
    --pile mixed data/sr_pile_mixed_v2 model1_reassembly/results/pile_solutions/pile_mixed_v2_normal_solution.json.gz \
                model1_reassembly/results/pile_solutions/pile_mixed_v2_sideways_solution.json.gz \
    --out model1_reassembly/results/pile_orientation.json
```

| Pile | Strips upside down at input | Neighbour accuracy | Strict neighbour accuracy | Flip accuracy | Chains (upside down) | Strict, chains turned | Flip, chains turned |
|---|---|---|---|---|---|---|---|
| normal | 49.6% | 0.961 | **0.443** | **0.461** | 445 (237) | 0.939 | 0.973 |
| sideways | 49.9% | 0.926 | **0.467** | **0.504** | 987 (491) | 0.892 | 0.959 |
| mixed | 50.0% | 0.908 | **0.466** | **0.516** | 918 (407) | 0.882 | 0.962 |

**Why they are low.** A chain and the same chain turned 180° (order reversed, every strip
flipped) have the same joins and the same score, so the solver cannot tell which reading is
upright. Nothing in the pile pipeline decides it, and about half the chains come out upside
down: 237 of 445, 491 of 987, 407 of 918. Every strip in such a chain counts as wrongly
oriented, and every join in it fails the strict test. Within a chain the orientation is nearly
always consistent: turning each chain to its majority reading (using the ground truth, an upper
bound for a page-orientation step that does not exist yet) lifts flip accuracy to 0.96–0.97 and
strict accuracy to 0.88–0.94. What is left after turning is strips placed in the wrong
orientation inside a chain, and the gap between neighbour accuracy and turned strict accuracy.

So "joins found" (neighbour accuracy) counts a join whichever way up its page came out; a
reader who needs pages upright gets roughly half of them upside down. The pile results should
say so next to the headline numbers, with these two values.

## Q10. Is there an `assembly.json`-type provenance record?

**No.** `git grep assembly.json` finds it only in Model 2's
`docs/readable_pdf_investigation.md` (lines 55, 346, 537), where it is proposed and marked "I
did not make it". `Solution.save` (`src/strip/contract.py:90-92`) writes only `chains`,
`flipped` and `joins`; the confidence kind (`margin` here), the `Settings`, the code commit and
the model files are not recorded, and no `assembly*.json` exists under `runs/`. The record is
being added in a separate change, pile inference without ground truth (miletic22/strip-reconstruct-share#8), which can use the SHA-256 manifest `models/SHA256SUMS` from miletic22/strip-reconstruct-share#6 for the model hashes.
