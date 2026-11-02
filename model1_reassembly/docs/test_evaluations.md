# Every evaluation on a Model 1 test set

Repeated evaluation on the same test set reduces how independent its result is. This page lists
every scored run on a Model 1 test set that left a result file, with its time (file modification
time on the author's machine, 2026, local time). Times come from `runs/`; the files are not all
shipped.

## Large test piles

| Pile | Run | Time | Settings | Result file |
|---|---|---|---|---|
| sideways | edge only | 31 Oct 03:14 | before any dev pile existed | `runs/scale/sr_pile_sideways_edge.json` |
| sideways | edge + contour | 31 Oct 03:20 | before any dev pile existed | `runs/scale/sr_pile_sideways_contour.json` |
| sideways | freeze 2 | 31 Oct 11:41 | frozen on `sr_devpile_sideways` (built 10:37) | `runs/scale/sr_pile_sideways_frozen2.json` |
| sideways | freeze 3 | 31 Oct 14:05 | frozen on the dev pile | `runs/scale/sr_pile_sideways_frozen3.json` |
| sideways | freeze 4 (reported) | 31 Oct 19:41 | frozen on the dev pile | `runs/scale/sr_pile_sideways_frozen4.json` |
| normal | old pipeline, for comparison (stated in the freeze) | 31 Oct 19:25 | `docs/normal_pile_v2_frozen.md` | `runs/scale/sr_pile_normal_v2_old.json` |
| normal | frozen pipeline (reported) | 31 Oct 19:25 | `docs/normal_pile_v2_frozen.md` | `runs/scale/sr_pile_normal_v2_frozen.json` |
| mixed | reported | after both | reuses the strip images of the two piles above | `results/pile_mixed_v2_test.json` |
| normal, spread 0.6 (`sr_pile_normal_s06`) | `solve_pile.py`, run once | 1 Nov 20:16 | frozen `main` 9a2ff1f; `docs/spread06_test_plan.md` | `results/pile_normal_s06_test.json` |
| sideways, spread 0.6 (`sr_pile_sideways_s06`) | `solve_pile.py`, run once | 1 Nov 20:41 | same | `results/pile_sideways_s06_test.json` |
| mixed, spread 0.6 (`sr_pile_mixed_s06`) | `solve_pile.py`, run once | 1 Nov 21:01 | same; reuses the two piles above | `results/pile_mixed_s06_test.json` |
| mixed, spread 0.6, perfect routing | `solve_pile.py --oracle-feed`, run once | 1 Nov 21:21 | same | `results/pile_mixed_s06_oracle_routing.json` |

The freezes and what changed between them are in `docs/sideways_results.md` and
`docs/sideways_pile_frozen.md`.

## Single-page test sets

- The real benchmarks D1 (S-MARQUES) and D2 (S-ISRI-OCR) and the Serbian test set were also
  scored for EdgeNet variants that were not shipped: `runs/deep/s0tta_v2/bench_*.json` and
  `runs/deep/s0tta_v2ft/bench_*.json`. The shipped v1 was chosen on D3, which also favours it,
  but the rejected variants' test numbers were computed.
- The review rule was amended after every candidate rule had been evaluated on every set,
  held-out ones included (paper appendix, "Deviations from the Protocol").
- Sideways tests A and B were run before test C. Test C uses other pages, but the same 14
  documents (`docs/sideways_frozen_v2.md`).
- Sideways test C at spread 0.6 (`runs/deep/sr_testC_sideways_s06`, the same 105 pages, seed
  6303): scored once, 1 Nov 21:32, with the frozen commands of `docs/sideways_frozen_v2.md`
  (`results/sideways_testC_s06_single_page.json`).
- The feed detector was run once on `sr_pile_normal_v2` (spread 0) as a reference for this test
  (`results/feed_normal_v2_reference.json`). It scores the detector only, not the pile.

## Simulator settings

Every v2 set (train2, both dev piles, the three test piles, test C) was generated with the same
physical settings and `param_spread = 0`. The test piles therefore do not test variation of the
simulator's settings; see `MODEL_CARD.md`, "What these intervals do not cover". The
`*_s06` sets above were built at spread 0.6 to measure that (`docs/spread06_results.md`).
