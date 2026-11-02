# Test at simulator spread 0.6: results (1 November 2026, run once)

Plan: `model1_reassembly/docs/spread06_test_plan.md`, committed and pushed (9deafce) before any
set was built. The pipeline is the frozen one on `main` at `9a2ff1f`. Nothing was retrained or
re-tuned, and none of the open PRs was applied. Each set was built, solved and scored once. All
18 jobs ran one at a time through `tools/run_pool.py`, and every one finished on its first start:
no restart and no back-off.

In the v2 test sets, every page was shredded with identical simulator settings (spread 0). Here
each page draws every physical knob within ×/÷1.6 of its value. Pages, page order, `flip_prob`,
`drop_blank` and every other setting match the original sets; only the seeds differ (6025, 6024,
6303).

## Results

Intervals: 95%, resampling whole pages (`pile_ci.py`, 2,000 resamples). For test C they come
from resampling documents, as for the shipped number. "–" means no interval was computed for the
spread-0 run.

| Set | Measure | Spread 0 (shipped) | **Spread 0.6** |
|---|---|---|---|
| Normal pile (193 pages; 10,664 / 10,655 strips) | True joins found | 96.1% (95.6–96.6) | **87.7% (86.7–88.6)** |
| | Joins right | 98.5% (98.2–98.7) | **93.2% (92.5–93.9)** |
| | Review for 99.9% precision | 4.2% (3.4–5.4) | **26.1% (23.1–29.4)** |
| | Accepted without review | 9,789 | 7,276 |
| | Feed: inked strips called normal | 90.6% (reference run, see below) | 90.2% |
| Sideways pile (193 pages; 13,823 / 13,817 strips) | True joins found | 92.6% (92.1–93.1) | **88.4% (87.0–89.8)** |
| | Joins right | 98.3% (98.1–98.6) | **96.6% (96.1–97.1)** |
| | Review for 99.9% precision | 11.5% (10.3–13.6) | **19.2% (16.7–21.6)** |
| | Accepted without review | 11,360 | 10,066 |
| | Feed: inked strips called sideways | 99.7% | 99.7% |
| Mixed pile, detector routing (193 pages; 12,274 / 12,260 strips) | True joins found | 90.8% (89.9–91.5) | **87.3% (86.0–88.5)** |
| | Joins right | 96.6% (96.1–97.0) | **95.0% (94.4–95.6)** |
| | Review for 99.9% precision | 13.4% (11.0–15.6) | **19.5% (15.4–24.2)** |
| | Accepted without review | 9,832 | 8,929 |
| | Feed: inked strips routed right | 95.9% (413 wrong) | 95.8% (423 wrong) |
| Mixed pile, perfect routing | True joins found | 94.8% (–) | 91.2% (89.8–92.5) |
| | Joins right | 98.7% (–) | 97.4% (96.9–97.8) |
| | Review for 99.9% precision | 9.9% (–) | 16.3% (12.6–19.1) |
| Sideways test C (105 pages, 14 documents) | Inked single-page accuracy | 94.7% (93.7–95.4) | **93.9% (92.3–95.3)** |
| | Pages with every join right | 14.3% | 14.3% |
| | Strips claimed > 0.999: share, actually right | 71.1%, 100% | 69.2%, 100% |
| | Feed: inked strips called sideways | 99.8% | 99.8% |

Files: `results/pile_{normal,sideways,mixed}_s06_test.json` and `_ci95.json`,
`results/pile_mixed_s06_oracle_routing.json` and `_ci95.json`,
`results/sideways_testC_s06_single_page.json`, `results/feed_testC_s06.json` and
`results/feed_normal_v2_reference.json`. Spread-0 values: the shipped files of the same names
without `_s06`, and `feed_net.json`.

## Reading

**The piles lose ground at spread 0.6, and review is hit hardest.** On the sideways and mixed
piles, 3.5–4.2 fewer points of true joins are found and precision falls by 1.6–1.7 points. Joins
to review for 99.9% precision rise from 11–13% to about 19%, and from 9.9% to 16.3% with
perfect routing. The intervals do not overlap for any of these. The pile models (contour
calibration, GBM re-scorer) were fitted at a single simulator setting, so this was the
expected direction. The shipped pile numbers hold for that setting; they overstate how the
system does when shredder and scanner vary from page to page.

**Within a known page, sideways ordering barely moves.** Test C goes from 94.7% to 93.9%. The
intervals overlap, and high-confidence claims are still all right.

**The normal-pile drop is mostly feed routing, and it is not caused by the spread.** The
plan ran the normal pile through `solve_pile.py`, the one command. The detector judged 9.8% of
its inked strips sideways, which is over the 5% threshold for a mixed pile. So it split the
pile and sent 1,025 strips to the sideways pipeline. There they could not join their true
neighbours, and the joins found among them were only 53% right. The spread-0 reference run
shows the same: on `sr_pile_normal_v2` the detector calls 9.4% of inked strips sideways and
also calls the pile mixed. The shipped normal-pile result never went through the detector. It
came from `run_pile.py` directly, which amounts to perfect routing. So the normal row compares
the one command against a run that skipped routing. The 9,630 strips routed to the normal part
are a better guide to the pipeline itself: 92.7% of that part's true joins found, 97.1% right,
6.9% to review. That is still a drop from 96.1%, 98.5% and 4.2%, but it is not like for like.

**This is a gap in the shipped results.** At either spread, a pile fed entirely the normal way
and solved with the documented one command is treated as mixed under the edge-calibrated
simulator. The detector's 2.5% sideways rate on normal strips was measured on `sr_pile10k`,
from the original simulator. The plan did not cover solving `sr_pile_normal_v2` itself through
`solve_pile.py`, which would score that test pile again. That is left to Goran.

**Expectation stated in the plan:** a drop on every measure, largest for review at 99.9% and on
the sideways pile, with feed detection holding. Review and the pile measures behaved as
expected. Feed detection held for sideways strips, but not for normal-feed strips, and that
failure was there at spread 0 already.

## Rows for `docs/test_evaluations.md`

That page is added by PR #28, which is not merged yet. These rows belong in its "Large test
piles" table:

| Pile | Run | Time | Settings | Result file |
|---|---|---|---|---|
| normal, spread 0.6 (`sr_pile_normal_s06`) | `solve_pile.py`, run once | 1 Nov 20:16 | frozen `main` 9a2ff1f; `docs/spread06_test_plan.md` | `results/pile_normal_s06_test.json` |
| sideways, spread 0.6 (`sr_pile_sideways_s06`) | `solve_pile.py`, run once | 1 Nov 20:41 | same | `results/pile_sideways_s06_test.json` |
| mixed, spread 0.6 (`sr_pile_mixed_s06`) | `solve_pile.py`, run once | 1 Nov 21:01 | same; reuses the two piles above | `results/pile_mixed_s06_test.json` |
| mixed, spread 0.6, perfect routing | `solve_pile.py --oracle-feed`, run once | 1 Nov 21:21 | same | `results/pile_mixed_s06_oracle_routing.json` |

And under "Single-page test sets":

- Sideways test C at spread 0.6 (`runs/deep/sr_testC_sideways_s06`, the same 105 pages, seed
  6303): scored once, 1 Nov 21:32, with the frozen commands of `docs/sideways_frozen_v2.md`
  (`results/sideways_testC_s06_single_page.json`).
- The feed detector was run once on `sr_pile_normal_v2` (spread 0) as a reference for this test
  (`results/feed_normal_v2_reference.json`). It scores the detector only, not the pile.
