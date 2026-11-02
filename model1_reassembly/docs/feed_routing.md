# Feed routing in `solve_pile.py`

`solve_pile.py` asks the feed detector (`src/strip/feed_net.py`) for a call on every strip, then
decides whether the pile was fed normally, sideways or mixed. A mixed pile is split, and each
part is solved on its own. A join between strips in different parts can never be found.

## The fault

The pile used to be decided from the share of inked strips with a sideways log-odds above 0.
Between 5% and 95% the pile was called mixed. The normal-feed piles are over that line:
9.4% of inked strips on the normal test pile at spread 0, and 9.8% at spread 0.6
(`docs/spread06_results.md`). So the one documented command split an all-normal pile and sent
about 1,000 normal strips to the sideways pipeline.

Most of these strips hold only a ruled line, such as a table border, which runs along a
normal-feed strip. On the strip it looks like a text line on its side. The detector's call on
them is weak: on the normal dev pile, 535 inked strips were called sideways, and only 39 of
them had a log-odds above 2. The misjudged strips sit together on the page, so 213 of the 356
with an inked true neighbour have every inked true neighbour misjudged too. One page, a
landscape page, was called sideways on all 43 of its inked strips.

The sideways dev pile has weak calls too: 10% of its inked strips have a log-odds under 1.2,
and 1% under -0.15. Moving the 0 cut-off would not fix this.

## The rule

1. The pile is decided from the confident strips only, those with |log-odds| > 1.5
   (`CONFIDENT` in `solve_pile.py`). The 5% / 95% bounds are unchanged.
2. A pile decided normal or sideways is not split.
3. In a mixed pile, confident strips go by their call. Uncertain strips and blank strips go by
   their length as extracted: under 3,000 px goes sideways (A4: about 2,480 px fed sideways,
   3,508 px fed normally).

`solve_pile.route` holds the rule. It was tuned on the dev piles only: `sr_devpile_normal_v2`,
`sr_devpile_sideways`, and `sr_devpile_mixed`. The mixed pile was built for this from the two dev
piles (`make_pile_mixed.py data/sr_devpile_mixed --normal data/sr_devpile_normal_v2 --sideways
data/sr_devpile_sideways`): the same 151 pages, 9,638 strips, 5,556 of them sideways. No test
pile and no spread-0.6 set was run.

## Dev results

Misrouted strips, all strips counted (inked strips in brackets). From
`results/feed_routing_dev.json`, made by `large_piles/feed_routing_dev.py`.

| Dev pile | Strips (inked) | Before: decision, share | Before: misrouted | After: decision, share | After: misrouted |
|---|---|---|---|---|---|
| normal | 8,418 (7,233) | mixed, 7.4% | 708 (535) | **normal**, 0.9% | **0 (0)** |
| sideways | 10,678 (7,845) | sideways, 98.9% | 0 (0) | sideways, 99.4% | 0 (0) |
| mixed | 9,638 (7,660) | mixed, 56.1% | 468 (311) | mixed, 52.6% | **328 (171)** |

The share is the sideways share the pile was decided on: of all inked strips before, of the
confident strips after.

Choice of the 1.5 cut-off, on the dev piles:

| Cut-off | Normal pile share | Sideways pile share | Mixed pile misrouted |
|---|---|---|---|
| 1 | 3.1% | 99.4% | 378 |
| **1.5** | **0.9%** | **99.4%** | **328** |
| 2 | 0.6% | 99.6% | 354 |
| 3 | 0.5% | 99.8% | 406 |

Between 1 and 3, every cut-off routes the normal and sideways piles whole. On the uncertain
strips of the mixed pile, length is right for 86% of strips and the detector's sign for 71%.

## What fragment voting would add

Each uncertain strip could be routed by the calls of the strips it joins. Before routing,
there are no joins to use: the join scores come from a feed-specific EdgeNet, inside each
part's pipeline. As a bound, the uncertain and blank strips of the mixed dev pile were
re-routed by the mean call of the confident strips within 3 places on their true page.
This gives 173 misrouted strips (97 inked), against 328 for the length rule. Getting there
without ground truth needs neighbours before routing: for example, a feed-agnostic shortlist,
or a second pass that re-routes the strips each part's solve left unjoined. That is
left for later.

## Not covered

- Pages other than A4 still depend on the length rule in a mixed pile. On the dev normal pile,
  the length rule is right for only 83% of inked strips, because of landscape and Letter pages.
  In a pile decided normal or sideways, length is not used.
- The test pile numbers in `docs/spread06_results.md` were made with the old rule and were not
  rerun.
