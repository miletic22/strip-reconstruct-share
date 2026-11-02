# Test at simulator spread 0.6: plan (written before any set was built)

This plan was committed and pushed before any of the sets below was built, solved or scored.
It is a one-time test. Each set is scored once, and nothing is tuned on these sets.

## Why

Every v2 set was built with `param_spread = 0`: every page was shredded with identical
simulator settings. That covers train2, both dev piles, the three test piles
(`data/sr_pile_normal_v2`, `data/sr_pile_sideways`, `data/sr_pile_mixed_v2`) and sideways
test C (`runs/deep/sr_testC_sideways_v2`). The repo's own rule (`src/strip/shredder.py`,
module docstring) says test sets use spread 0.6. Each physical knob in `SPREAD_KEYS` is then
drawn per page within ×/÷1.6 of its value. The pile models (contour calibration, GBM
re-scorer, feed detector, comb2) were fitted and tested at one exact setting. This run
measures how the frozen system holds up when each page draws its own settings.

## Pipeline: frozen, current `main`

- Pipeline code and weights: `main` at commit `9a2ff1f` (merge of #4). No retraining, no
  re-tuning, no threshold changes, and none of the open PRs (#5–#29) applied. Results may differ
  once some of them merge (for example #26, turned-strip signatures). The point here is the
  pipeline that produced the reported numbers.
- The only code change is on this branch, commit `6c042b4`. It adds options to the set
  builders, a set name for test C at spread 0.6, and a one-set feed evaluation. With no new
  option given, every script behaves as before:
  - `sideways_sets_v2.params(seed, spread=0.0)`; `sideways_sets_v2.py C <out> --seed --spread`
    rebuilds test C from the same 105 pages in the same order;
  - `make_pile_normal_v2.py test --out --seed --spread`;
  - `make_pile_sideways.py <out> --seed --spread`;
  - `make_pile_mixed.py <out> --normal <pile> --sideways <pile>`;
  - `sideways_eval.py` and `sideways_contour.py` know the set `C_s06`
    (`sideways_contour.py C_s06` applies the frozen `models/sideways/contour_cal.json`, as for `C`);
  - `python -m strip.feed_net eval-set <dataset> normal|sideways <out.json>`: the existing
    `eval` record for one set.
- **Check that the default is unchanged.** Before this plan was written, three checks were run.
  `params(seed)` with each original seed equals the stored `generator_params.json` of
  `sr_pile_normal_v2`, `sr_pile_sideways` and `sr_testC_sideways_v2`, field for field. Test C's
  first two pages were re-shredded at seed 303 and spread 0. All 129 strips are byte-identical
  to the stored set.
- **Where it runs.** Run root `R = /Users/goranmiletic/Code/strip-reconstruct/runs/spread06/root`
  holds a `git archive` of `6c042b4` with its own `uv sync --frozen` environment, so later merges
  cannot change the code mid-run. Read-only inputs are linked in from the original folder:
  `runs/deep/sr_test_4mm`, `runs/deep/sr_testC_sideways_v2`, `runs/physical/tear_grid.json` and
  `data/sr_testC_pdfs`. `data/sr_pile10k_pdfs` is the repo copy, checked identical (SHA-1 of
  all 193 files). Every output goes to a new folder; no existing set or run is written to.

## Sets

`S = /Users/goranmiletic/Code/strip-reconstruct`. Everything except seed and spread is as in the
original test set: the same pages, page order, simulator settings, worker count, `flip_prob`
and `drop_blank`.

| New set | Original | Pages | flip_prob | drop_blank | Original seed | **New seed** | **Spread** |
|---|---|---|---|---|---|---|---|
| `$S/data/sr_pile_normal_s06` | `data/sr_pile_normal_v2` | 193 (`data/sr_pile10k_pdfs`) | 0.5 | false | 2025 | **6025** | **0.6** |
| `$S/data/sr_pile_sideways_s06` | `data/sr_pile_sideways` | the same 193, turned 90° | 0.5 | false | 2024 | **6024** | **0.6** |
| `$S/data/sr_pile_mixed_s06` | `data/sr_pile_mixed_v2` | the same 193; each page from one of the two piles above, by the same name hash | – | – | – | – (links) | 0.6 |
| `$S/runs/deep/sr_testC_sideways_s06` | `runs/deep/sr_testC_sideways_v2` | the same 105 pages, 14 documents, turned 90° | 0 | true | 303 | **6303** | **0.6** |

## Commands

All from `R`, with `UV_OFFLINE=1 UV_FROZEN=1`. Each line goes through `tools/run_pool.py` as a
job file with one job, one at a time and never in parallel. Before each one,
`ps aux | grep -E "run_pile|solve_pile|strip.scale|shredder"` must show no other pile job.

Build (free disk checked first: 128 GB free, above the 30 GB floor):

```
uv run python model1_reassembly/large_piles/make_pile_normal_v2.py test --out $S/data/sr_pile_normal_s06 --seed 6025 --spread 0.6
uv run python model1_reassembly/large_piles/make_pile_sideways.py $S/data/sr_pile_sideways_s06 --seed 6024 --spread 0.6
uv run python model1_reassembly/large_piles/make_pile_mixed.py $S/data/sr_pile_mixed_s06 --normal $S/data/sr_pile_normal_s06 --sideways $S/data/sr_pile_sideways_s06
uv run python model1_reassembly/sideways_feed/sideways_sets_v2.py C $S/runs/deep/sr_testC_sideways_s06 --seed 6303 --spread 0.6
ln -s $S/runs/deep/sr_testC_sideways_s06 runs/deep/sr_testC_sideways_s06
```

Solve and score the piles. `solve_pile.py` is the one command behind the mixed-pile result
(`docs/mixed_pile_results.md`). It runs the frozen normal and sideways pipelines
(`docs/normal_pile_v2_frozen.md`, `docs/sideways_pile_frozen.md` freeze 3) on whatever
the feed detector routes to them:

```
uv run python model1_reassembly/large_piles/solve_pile.py $S/data/sr_pile_normal_s06   $S/runs/spread06/normal_s06
uv run python model1_reassembly/large_piles/solve_pile.py $S/data/sr_pile_sideways_s06 $S/runs/spread06/sideways_s06
uv run python model1_reassembly/large_piles/solve_pile.py $S/data/sr_pile_mixed_s06    $S/runs/spread06/mixed_s06
uv run python model1_reassembly/large_piles/solve_pile.py $S/data/sr_pile_mixed_s06    $S/runs/spread06/mixed_s06_oracle --oracle-feed
uv run python model1_reassembly/large_piles/pile_ci.py <pile> $S/runs/spread06/<run>/*_solution.json > $S/runs/spread06/<run>/ci95.json
```

`pile_ci.py` runs once per run above, with the default 2,000 resamples and seed 0, over all the
part solutions the run wrote. If the detector splits a single-feed pile, that means both parts.

Test C, the frozen commands of `docs/sideways_frozen_v2.md` with the set name `C_s06`:

```
uv run python model1_reassembly/sideways_feed/sideways_contour.py C_s06
uv run python -m strip.deep.compat runs/deep/sr_testC_sideways_s06 runs/compat/sr_testC_sideways_s06_so.npz --edgenet models/deep/edgenet_s0_sidewaysonly.pt --calibration models/deep/calibration_s0_sidewaysonly.json
mkdir -p runs/sideways/C_s06 && uv run python -m strip.deep.rhythm score runs/deep/sr_testC_sideways_s06 runs/sideways/C_s06/rhythm.npz --model models/deep/rhythm_s0.pt
uv run python model1_reassembly/sideways_feed/sideways_eval.py eval C_s06 edge rhythm contour --comb models/sideways/comb2_edge_rhythm_contour.json --save $S/runs/spread06/testC_s06/eval_edge_rhythm_contour.json
```

(`models/sideways/comb2_edge_rhythm_contour.json` and `contour_cal.json` are byte-identical to
the `runs/sideways/` copies the original run used.)

Feed detector:

```
uv run python -m strip.feed_net eval-set runs/deep/sr_testC_sideways_s06 sideways $S/runs/spread06/testC_s06/feed.json
uv run python -m strip.feed_net eval-set $S/data/sr_pile_normal_v2 normal $S/runs/spread06/reference/feed_normal_v2.json
```

The second line is a spread-0 reference. The normal v2 pile was never run through the detector
(its shipped result came from `run_pile.py` directly). It uses the frozen model on an existing
set and changes nothing.

## Metrics

Each with the spread-0 value next to it, from `model1_reassembly/results/`:

| Measure | Sets | Source | Interval |
|---|---|---|---|
| True joins found | three piles | `pile_ci.py` `joins_found` | page bootstrap 95% |
| Joins right (join precision) | three piles | `pile_ci.py` `precision` | page bootstrap 95% |
| Joins to review for 99.9% precision | three piles | `pile_ci.py` `review_999` | page bootstrap 95% |
| Joins accepted without review, pages with every join right, pieces per page, page ARI | three piles | `solve_pile.py` `result.json` | – (reported, not headline) |
| Inked single-page accuracy | test C | `sideways_eval.py eval` `inked_single_page`, `ci95` | document bootstrap 95%, as the shipped test C number |
| Feed detector accuracy | three piles, test C | `result.json` `feed`: share of inked strips routed to their true feed (single-feed piles: the sideways share or its complement; mixed: `strip_accuracy_inked`); `eval-set` `strip_accuracy` for test C | – |

Spread-0 values compared against: `pile_normal_v2_ci95.json`, `pile_sideways_ci95.json`,
`pile_mixed_v2_ci95.json`, `pile_mixed_v2_test.json`, `pile_mixed_v2_oracle_routing.json`,
`sideways_testC_single_page.json` and `feed_net.json` (sr_pile_sideways, sr_testC_sideways_v2).

## Rules for the run

- Each set is scored exactly once. A completed score is never re-run, and no setting changes
  after a result is seen.
- If a job dies before it writes its result (memory, crash), the same command is started again
  unchanged, and the report says so. Nothing else is restarted.
- If the numbers drop, the report says so plainly. Nothing is re-tuned to recover them.
- Report: `model1_reassembly/docs/spread06_results.md`, result JSONs in
  `model1_reassembly/results/`, one row per set in `model1_reassembly/docs/test_evaluations.md`.
- Expectation, stated now: some drop on every measure, largest where a fitted model sits on the
  exact training setting. That means the GBM re-scorer and the contour calibration, through
  review at 99.9%, and the sideways pile. Feed detection should hold, since it reads letter
  orientation rather than edge physics.
