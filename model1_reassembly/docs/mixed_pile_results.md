# Mixed-feed pile: one command, feed detected strip by strip (31 October 2026)

`model1_reassembly/large_piles/solve_pile.py <pile> <out_dir>`:
1. detects how each strip was fed (`strip.feed_net`, a small CNN reading letter orientation);
2. splits a mixed pile;
3. runs each part through its frozen pipeline (`model1_reassembly/docs/normal_pile_v2_frozen.md`,
   `model1_reassembly/docs/sideways_pile_frozen.md` freeze 3).

Strips with too little ink for the detector are routed by length. An A4 page fed sideways gives
strips about 2,480 px long; fed normally, about 3,508 px.

**The pile:** `model1_reassembly/large_piles/make_pile_mixed.py --v2` builds `data/sr_pile_mixed_v2`. It has the
193 held-out test pages, each taken whole from either the normal-feed or the sideways test pile
(by a hash of its name). That gives 12,274 strips, 6,836 of them sideways, with half the strips
upside down and blank strips kept. Both halves use the edge-calibrated simulator. Nothing was
tuned on this pile.

| Measure | First version (old settings, original simulator for the normal half) | **Current, detector routing** | Current, perfect routing |
|---|---|---|---|
| Pile called | mixed (57% sideways) | mixed (58% sideways) | – |
| Inked strips routed right | 98.9% | 95.9% | 100% |
| Low-ink strips routed right by length | – | 91.9% | 100% |
| True joins found | 61.8% | **90.8%** | 94.8% |
| Join precision | 83.2% | **96.6%** | 98.7% |
| Joins to review for 99.9% precision | 32.0% | **13.4%** | 9.9% |
| Joins accepted without review | 6,102 | **9,832** | 10,452 |

The two "current" columns differ only in routing.
- **Cost of routing mistakes:** about 4 points of joins found, 2 points of precision, and 620
  joins that could otherwise be accepted. A strip sent to the wrong part cannot join its true
  neighbours.
- **Detector accuracy is lower on this pile:** 95.9% of inked strips routed right, against 98.9%
  on the first mixed pile. Its normal half now comes from the edge-calibrated simulator.
- **The pool backed off once** (RAM 76%): it stopped one of the two runs and restarted it later.

## Next step this points to

**Route by evidence, not only by the detector.** A strip whose best joins all lie in the other
part was probably misrouted. A second pass could move each part's leftover single strips to the
other part and re-solve.
