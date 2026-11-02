# Pile join confidence: calibration and what it is worth

The pile pipeline (`large_piles/run_pile.py`) scores each join by its margin: the join's
log-odds over the best alternative successor of the left strip or predecessor of the right
strip, through a sigmoid (`global_solve.join_confidence(kind="margin")`). The 1.5–1.8%
calibration error quoted for Model 1 is a different quantity: MCMC join marginals on single
pages (`results/posterior_learned.json`). It does not apply to piles.

## The raw margin is not a probability

On the three test piles the raw margin ranks joins well, but it is far from a probability. It
is under-confident: the joins are 97–98% right, but the mean score is 0.80–0.90.

| Test pile | Joins | Right | Mean score | ECE | Joins scored < 0.1 that are right |
|---|---|---|---|---|---|
| Normal feed (`sr_pile_normal_v2`, frozen) | 10,219 | 98.5% | 0.798 | 18.7% | 81.6% |
| Sideways (`sr_pile_sideways`, freeze 3) | 12,836 | 98.3% | 0.902 | 8.2% | 86.7% |
| Mixed feed (`sr_pile_mixed_v2`) | 11,356 | 96.6% | 0.901 | 6.5% | 68.1% |

On the normal test pile every wrong join scored below 0.1. The dev piles show the same
pattern (ECE 15.9% normal, 8.7% sideways).

## Calibration fitted on the dev piles

`strip.join_cal`: p = sigmoid(a · margin + b). There is one fit per feed, each on that feed's
dev pile only, from the frozen dev solutions (no re-solving):

| File | Fitted on | a | b | Joins (wrong) | SHA256 |
|---|---|---|---|---|---|
| `models/scale/pile_join_cal_normal.json` | `sr_devpile_normal_v2`, `devn9_0.4_15_-1` | 0.2146 | 6.117 | 8,103 (55) | `941ed9ba574f1345e0aca4e3743b205f9f877202c34e4c30621091317b352672` |
| `models/scale/pile_join_cal_sideways.json` | `sr_devpile_sideways`, `devs9_2_15_-1` | 0.1083 | 4.796 | 9,982 (92) | `35e34f29074cc3834c1284d5a2ecc3b6c1e9b1af31eba20817ee2370efe165dd` |

```bash
uv run python model1_reassembly/large_piles/join_cal.py fit data/sr_devpile_normal_v2 \
    runs/scale/devn9_0.4_15_-1_solution.json models/scale/pile_join_cal_normal.json
uv run python model1_reassembly/large_piles/join_cal.py fit data/sr_devpile_sideways \
    runs/scale/devs9_2_15_-1_solution.json models/scale/pile_join_cal_sideways.json
```

**How the form was chosen (dev only).** Page-disjoint 2-fold cross-validation, 10 random
splits on each dev pile, compared Platt and isotonic regression on the margin:

| Dev pile | Raw ECE / Brier | Platt ECE / Brier | Isotonic ECE / Brier |
|---|---|---|---|
| Normal | 15.9% / 0.094 | 0.35% / 0.0060 | 0.96% / 0.0068 |
| Sideways | 8.7% / 0.074 | 0.29% / 0.0089 | 1.80% / 0.0131 |

Platt was better on both piles. It is also strictly increasing, so the examiner's review
order and the review shares in the frozen results do not change. `run_pile.py` applies it when
given the calibration file as its 8th argument, and `solve_pile.py` passes the feed's file.

## Test piles, scored once

The method was committed (`66b26fa`) before any test pile was scored with it. The test piles
were then scored once, from the existing frozen solutions. Full tables:
`results/pile_join_calibration.json`.

| Test pile | ECE raw → calibrated | Brier raw → calibrated | Mean p vs right | Least confident 10%: mean p vs right | Joins at p ≥ 0.99: right |
|---|---|---|---|---|---|
| Normal feed | 18.7% → **0.5%** | 0.097 → 0.012 | 98.9% vs 98.5% | 90.3% vs 84.8% | 99.91% (9,780) |
| Sideways | 8.2% → **0.7%** | 0.076 → 0.015 | 99.1% vs 98.3% | 94.4% vs 85.8% | 99.37% (11,838) |
| Mixed feed | 6.5% → **2.6%** | 0.060 → 0.031 | 99.2% vs 96.6% | 94.2% vs 67.5% | 98.36% (10,686) |

Reliability, calibrated (10 equal-width bins; empty bins left out):

| Pile | Bin | Joins | Mean p | Right |
|---|---|---|---|---|
| Normal | 0.5–0.6 | 4 | 0.582 | 0.000 |
| | 0.6–0.7 | 270 | 0.677 | 0.689 |
| | 0.8–0.9 | 19 | 0.866 | 0.053 |
| | 0.9–1.0 | 9,926 | 0.998 | 0.995 |
| Sideways | 0.8–0.9 | 73 | 0.876 | 0.425 |
| | 0.9–1.0 | 12,763 | 0.991 | 0.987 |
| Mixed | 0.6–0.7 | 1 | 0.603 | 0.000 |
| | 0.7–0.8 | 106 | 0.720 | 0.519 |
| | 0.8–0.9 | 33 | 0.876 | 0.424 |
| | 0.9–1.0 | 11,216 | 0.995 | 0.972 |

## What this means

- **On average, on a single-feed pile, the calibrated score is close to a probability.** ECE
  falls from 8–19% to under 1%, and the mean predicted probability is within 0.8 points of the
  share of right joins.
- **It does not transfer to the joins an examiner reads first.** In the least confident tenth
  it is over-confident by 5–9 points on single-feed piles and by 27 points on the mixed pile.
  Two reasons are known. The dev piles are in-sample for the re-scoring model
  (`pile_rerank_*.joblib` was fitted on them), so their margins are cleaner than on new pages
  (dev precision 99.3% / 99.1% against test 98.5% / 98.3%). On the mixed pile, strips sent to
  the wrong feed's pipeline (413 inked strips) cause wrong joins that no dev pile contains.
  Ten bins of equal width hide this, because nearly every join falls in the top bin.
- **Recommendation: describe the pile score as a review rank, not as a probability.** Put the
  least confident joins first; the calibrated value gives the expected share of wrong joins
  over a whole single-feed pile. Do not read a single join's value as "the chance this join is
  right", and do not read it as a probability on mixed-feed piles. An honest per-join
  probability needs dev data out of sample for the re-scorer, for example cross-fitted re-scorer
  scores on the dev piles or a third dev pile, and a mixed dev pile. Either needs new solves
  and is left to the author.
