# Plan: Model 1 across shredders (draft for review)

Status: **Phases 0–3 done; Phase 4 replaced by the blind test on new documents** (decided
3 Nov 2026; see `fresh_docs_test.md` and `robustness_frozen.md`). Phase 0 is done (#39). Decisions taken on 2 Nov 2026:
R = 2, EdgeNet retrained with three seeds, the same 193 test pages shredded anew, and report-only
(no pass/fail thresholds). The final values of everything marked "to freeze" go into
`robustness_frozen.md` (Phase 3) before any test set is built.

## Why

In real casework the shredder is unknown. The system must work for any shredder in a
realistic range, not only for the one simulated blade it was fitted on.

The spread-0.6 test (`docs/spread06_results.md`, PR #30) showed the gap. Every v2 set
(train2, dev piles, test piles, test C) was built at the same simulator settings
(`param_spread = 0`). When each page drew its own settings, the frozen system got worse:
- sideways pile: joins found 92.6 → 88.4%, review for 99.9% precision 11.5 → 19.2%;
- mixed pile: joins found 90.8 → 87.3%;
- single-page test C: barely moved (94.7 → 93.9%).

The pile-stage models were fitted at one setting only: the contour calibration, the GBM
re-scorer, the feed detector and the join calibration. They are the most likely cause.

The same test also found a routing bug. Through the documented one command
(`solve_pile.py`), an all-normal pile is called "mixed": 9.4% of inked strips look sideways,
mostly table rules, against a 5% threshold. About 1,000 strips are then sent to the sideways
pipeline. This holds at spread 0 too.

## How a shredder is modelled

One physical shredder has roughly fixed characteristics. Pages in one bag from it share them,
while different shredders differ a lot. The simulator models this as:

- **Shredder profile:** the central values of the physical knobs in `shredder.SPREAD_KEYS`.
  These cover cut-line wander, the shared tear and fibre loss at the cut, roughness, notches,
  whiskers, ink loss and smear at the edge, edge yellowing, bow and waviness, stretch, ragged
  ends, skew, and the scanner's light, colour, blur and noise.
- **Within-case variation:** a small per-page spread around the profile, the existing
  `param_spread`.

A **case** is one pile shredded with one profile. A **multi-shredder case** is a pile whose
pages come from 2–3 profiles.

### The range of profiles (to freeze)

- Each knob in `SPREAD_KEYS` is drawn log-uniformly within ×/÷ R of its current default.
  **R = 2** (0.5× to 2× each knob), with within-case spread 0.1.
- **Strip width** stays 4 mm ± the existing jitter in this round. Other widths are a
  separate study.
- **Anchor check, before anything else is fitted.** The cut-edge statistics of the three
  real shredders in D1–D3 (`physical_tests/contour_stats.py`) must fall inside the range the
  profiles produce. If one falls outside, widen R for the knobs that matter, then record the
  final R.
- **Out of scope**, unchanged: cross-cut shredders, wet or burned paper, handwriting-only
  pages.

## Phases

Rules for every phase:
- One heavy job at a time, through `tools/run_pool.py`.
- Dev data only for every choice.
- The spread-0.6 sets and the existing test piles are not used for any choice. They have
  already been scored.

### Phase 0: fix feed routing (dev only) — done, #39

Make the pile-level feed decision robust, so that all-normal piles are not split. Options,
in order:
1. Decide per fragment (mutual-best chains) by majority vote, not per strip.
2. Revisit the 5% rule using the dev piles' strip-level error rates.
3. Teach the detector table rules (retrain `feed_net` with ruled pages in the normal class).

Checks:
- Pass: the normal dev pile is routed as all-normal, and the mixed dev pile still splits
  correctly.
- Report how many strips are misrouted on each dev pile, before and after.
- No test pile is run in this phase.

### Phase 1: training and dev data across profiles

- **Training cases:** new train2-like sets, normal and sideways, from training-side
  documents. Each case draws its own profile. Proposed: 24 cases of about 20 pages per feed.
- **Dev piles:** about 6 dev piles, each with its own profile, plus 2 multi-shredder piles
  and 1 mixed-feed pile.
  - Build them from **held-out validation documents only** (`sha1(doc) % 1000 / 1000 < 0.12`)
    and from training-side pages that none of the refitted models are fitted on. The current
    dev piles reuse train2 and EdgeNet training pages (review finding 5).
  - Make them about the size of the test piles (193 pages). The re-scorer's features depend
    on pile size (review finding 4).
- **Data recording:** every set records its profile in `generator_params.json`, and
  `tools/data_sets.json` gets entries for every set.

### Phase 2: refit the pile-stage models across profiles

| Model | Change | Fixes |
|---|---|---|
| Feed detector `feed_net.pt` | retrain on the Phase 1 training cases (both feeds, all profiles), table rules included | spread-0.6 drop, routing |
| Contour calibration | one per feed, fitted **with flips on**, across profiles | review finding 9 |
| GBM re-scorer | fit on the Phase 1 dev piles with **cross-fitting**, so its scores on dev are out-of-sample | review finding 4, join calibration transfer |
| Join calibration (`join_cal`) | refit on the cross-fitted dev margins, including the mixed-feed dev pile | PR #18 tail over-confidence |
| EdgeNet log-odds calibration | fit at pile scale, or add log m as a feature; use the disjoint held-out split from PR #24 | review findings 2 and 8 |

**EdgeNet itself (decided: three seeds, run overnight).** The v1 cache options were not
recorded, so whether its training had per-page variation is unknown. Train EdgeNet with seeds
0, 1 and 2 on caches built with `strip.deep.bands --spreads` over the profile range, one after
another (about 1 hour each), with every command recorded in `TRAINING.md`; this also closes
audit C1. The three seeds give a ± over training runs, as for v1. The new EdgeNet replaces v1
only if its mean over seeds beats v1 on the dev piles and the D3 dev set; the choice is made
and written down before the freeze. Seed 0 is then the operational model: it gets its own
sideways fine-tune and calibrations, as in `TRAINING.md` §3.

### Phase 3: freeze

Commit `model1_reassembly/docs/robustness_frozen.md` and push it before any test set exists.
It records:
- every setting;
- the SHA256 of every model file;
- the code commit;
- the test-set seeds and profiles;
- the exact commands;
- the stated expectations.

### Phase 4: test, once (not run; replaced by the blind test on 500 new documents)

- **Pages.** The test piles reuse the 193 held-out test pages, newly shredded with new
  seeds. Profiles are drawn from the frozen range with seeds fixed in the freeze.
- **Sets:**
  - 8 single-shredder piles: 4 normal feed and 4 sideways. They include 2 corner profiles
    (all knobs at the low or the high end) and the profile tuned to D2/D3 (`tune_tear.py`).
  - 2 multi-shredder piles.
  - 1 mixed-feed pile.
  - Sideways test C rebuilt at 2 profiles.
- **Measures, per pile:** joins found, joins right, review share for 99.9% precision, ECE of
  the calibrated join score, and feed-routing errors. Each comes with a page-bootstrap 95% CI.
- **Headline:** the **worst pile**, alongside the mean and the per-pile table.
- **Secondary:** the old test piles and the spread-0.6 piles are also re-run with the frozen
  system and reported, labelled as previously seen sets.
- **No re-tuning after the test.** Any later change needs a new freeze and new test seeds.

### Phase 5: real shredders

The simulator range cannot prove behaviour on real paper. After Phase 4, run the blind
physical test (`docs/physical_protocol_shredder.md`) on at least two different real
shredders. For casework, keep the per-case step from the model card: shred and scan a few
known pages on the same machine, and refit the calibration.

## Cost and order

| Step | Machine time (rough) |
|---|---|
| Phase 0 | under 1 h of dev runs |
| Phase 1 builds | 2–4 h |
| Phase 2 refits | 1–3 h; EdgeNet arm +1 h per seed |
| Phase 4: 11 piles × about 20 min solve, plus builds and test C | 5–7 h |

Run it in sequence, one heavy job at a time. Phases 0 and 2 can be reviewed as PRs before
the freeze.

## Expectations (decided: report only)

No pass/fail thresholds. The freeze states in writing what is reported: every pile with its
intervals, the worst pile as the headline, and the comparison with the spread-0 and
spread-0.6 results. Nothing is re-tuned after the test, whatever the numbers.

## Machine safety

Parallel pile runs crashed this 32 GB Mac twice (31 Oct 2026), because jobs were started
without a resource guard. Throughout this plan:
- every heavy job goes through `tools/run_pool.py --cap 80 --hard 90`. It runs as many jobs in
  parallel as fit while CPU and RAM stay under 80%, starts the next only after the last one
  has ramped up (90 s), pauses the newest job when either goes over 80%, and stops the pool
  at 90% RAM;
- one session owns the job queue, so no other session starts heavy work;
- before the first job, check that nothing else heavy is running
  (`ps aux | grep -E "run_pile|solve_pile|strip.scale|shredder|strip.deep"`);
- EdgeNet training sets `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`;
  GPU memory is part of the same unified RAM;
- a pile solve peaks at about 13 GB (#29). A new cache build is measured on a small set first.

## Decisions (2 Nov 2026)

1. Range factor R = 2, within-case spread 0.1.
2. EdgeNet arm: yes, three seeds (0, 1, 2), trained one after another overnight.
3. Test pages: the same 193 held-out pages, shredded anew with new seeds and profiles.
4. Expectations: report only.
5. All fix PRs were merged before this plan (main at `428fb6e` or later), including #26.
