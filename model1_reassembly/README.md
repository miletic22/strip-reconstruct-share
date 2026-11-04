# Model 1: strip reassembly

Model 1 takes the strips of a strip-cut shredder and decides which strips form a page, in
what order, and how sure it is of each join. Model 2 (`model2_readable_page/`) turns its
output into a page a person can read.

```
strips (scans) ─► feed detector: normal or sideways? (src/strip/feed_net.py)
               ─► EdgeNet: an embedding of the ink at each cut edge (src/strip/deep/)
               ─► calibrated join log-odds (src/strip/deep/calibrate.py, compat.py)
               ─► large piles: shortlist of 48 candidates per strip (src/strip/scale.py),
                  full-resolution cut contour and edge roughness re-scoring (large_piles/)
               ─► page grouping and order (src/strip/global_solve.py)
               ─► page order + a probability per join + a review queue, least confident first
```

Results on simulated Serbian shreds and real third-party benchmarks, with 95% intervals:
[MODEL_CARD.md](MODEL_CARD.md). In short, with the current pipeline (`models/scale/pipeline_r2.json`):
97.7% and 98.5% single-page accuracy on real Portuguese and English shreds; on a blind test of
500 new Serbian documents in 36 simulated heaps of 10,600–14,400 strips, 94.0% of joins right
(93.4–94.5) and 90.9% of true joins found, 79.7–98.1% per shredder setting.

![From shuffled strips to Model 1's page](../docs/img/pipeline.jpg)

Model 1 trains and is tested on simulated shreds; the root README shows how the simulator
cuts and damages pages.

## Quickstart (about 10 minutes)

From the repository root:

```bash
uv sync --extra dev
uv run pytest                                          # all pass, 1 skipped
uv run python tools/fetch_data.py sr_pile_sideways     # test pile, about 0.9 GB (DATA.md)
uv run python model1_reassembly/large_piles/solve_pile.py data/sr_pile_sideways runs/try_sideways
uv run python model1_reassembly/large_piles/pile_ci.py data/sr_pile_sideways \
    runs/try_sideways/try_sideways_sideways_solution.json
```

`solve_pile.py` detects the feed, runs the matching pipeline and, because the pile has ground
truth, scores it (`runs/try_sideways/result.json`). A pile is split by feed only when its
confidently called strips disagree; weak calls, such as strips holding only a ruled line, do
not count (`docs/feed_routing.md`). At commit `9a2ff1f`, which produced the model card's
pile numbers, the last line reproduces its sideways row: joins found 92.6%, joins right
98.3%, review 11.5%. Later fixes change the pipeline slightly (turned-strip signatures #26,
coloured-ink handling #27, feed routing #39), so on current `main` expect small differences.
That command runs the v1 models (the default). To run the current pipeline, the one behind the
blind test, add `--pipeline models/scale/pipeline_r2.json`.
The shipped solutions reproduce the reported intervals exactly, without re-solving:

```bash
gunzip -k model1_reassembly/results/pile_solutions/*.gz
uv run python model1_reassembly/large_piles/pile_ci.py data/sr_pile_sideways \
    model1_reassembly/results/pile_solutions/pile_sideways_solution.json
```
A pile run takes a large share of a laptop's memory. Run one at a time, or several through
`tools/run_pool.py`, which only starts a job while CPU and RAM are under 75%.

## Projects

| Folder | What | Main entry points |
|---|---|---|
| `single_page/` | one page's strips at a time: benchmarks against published results, seeds, ablations, review rule, forensic likelihood ratios | `eval_seeds.py`, `ablation.py`, `h2h_paixao.py` |
| `paper_tools/` | figures and tables of the paper, read from result files | `paper_figures.py`, `paper_appendix.py` |
| `solver_studies/` | solver, posterior, review queue, page grouping and damage studies | `review_queue.py`, `posterior_learned.py`, `page_grouping.py` |
| `sideways_feed/` | pages fed into the shredder sideways (cut along the text lines): test sets, feed detector training set | `sideways_sets_v2.py`, `sideways_eval.py`, `feed_train_set.py` |
| `large_piles/` | whole heaps of strips: build the piles, solve them in one command, score them | `solve_pile.py`, `run_pile.py`, `pile_ci.py`, `make_pile_*.py` |
| `physical_tests/` | real cut edges: tune the simulator's tear, protocols for a blind test with a real shredder | `tune_tear.py`, `evaluate.py` |
| `demos/` | data exports for the demo pages | `export_demo3.py` |
| `archive/` | one-off checks, kept for the record | – |
| `docs/` | protocols, frozen settings and results of each study | see below |

The library is `src/strip/` (simulator, features, EdgeNet, calibration, solvers,
evaluation). Scripts import it as `strip`, and each script adds the project folders to
`sys.path` itself, so run them as files from the repo root.

Key documents: `docs/evaluation_protocol.md` (what each data set is for, fixed before the
final measurements), `docs/sideways_protocol.md` and `docs/sideways_results.md`,
`docs/normal_pile_v2_frozen.md`, `docs/sideways_pile_frozen.md`,
`docs/mixed_pile_results.md`, `docs/physical_protocol_shredder.md`.

## Rules of this model

- **Settings are frozen before a test run.** Tune on dev sets and dev piles. Write the
  settings down and commit them, then run the test set. Every test run and its freeze is in
  `docs/`.
- **Report intervals.** Resample whole pages or documents (`pile_ci.py`, `eval_seeds.py`),
  not single joins, which are not independent.
- **A join is a lead, not a fact.** Every join carries a probability; an examiner checks the
  least confident ones first.
- **One heavy job at a time**, or through `tools/run_pool.py`. Parallel pile runs have
  crashed a 32 GB laptop.

See also: [TRAINING.md](TRAINING.md) (how each weight file was made), [DATA.md](DATA.md)
(every data set, how to get or rebuild it), [MODEL_CARD.md](MODEL_CARD.md).
