# Real-world damage model

What a real bag of shredded Serbian government paper contains, beyond clean
strip-cut shreds. For each condition: what it breaks, who handles it, and how
it is measured. Every condition the simulator models is recorded per strip in
`ground_truth.json`, so results can be reported separately for each kind of damage.

Owners: SIM = shredder simulator (`src/strip/shredder.py`), EDGE = learned
edge model (`src/strip/deep/`), SOLVE = global solver (`src/strip/global_solve.py`),
TEXT = text search (`src/strip/textsearch.py`), EXTRACT = piece extraction
(`src/strip/pieces.py`), EVAL = evaluation (`src/strip/evaluate.py`, `benchmark.py`).

## Physical damage to strips

| Condition | What it breaks | Owner | Handling | Measured by |
|---|---|---|---|---|
| Missing strips | true neighbours absent; a join across the gap is wrong | SIM, SOLVE, EVAL | `drop_frac`; break cost in the solver ends a chain instead of forcing a join; report "likely gap here" with an estimated count of missing strips | accuracy vs drop rate (0–20%); gap-detection precision and recall |
| Folded-over / creased strips | part of the edge hidden or doubled; crease shadow looks like ink | SIM, EXTRACT, EDGE | fold occluding a span of the strip; crease lines; edge evidence masked where occluded, so scores use only visible length | accuracy vs share of edge length occluded |
| Torn strips (pieces of a strip) | pieces don't span the page, so the vertical offset is unknown | SIM, EDGE, SOLVE, EVAL | tear model splitting strips into 2–4 segments; the edge model also estimates vertical offset; the solver places segments in 2D (column and y) | fragment-level neighbour accuracy; offset error |
| Ragged or frayed ends, curl, bow | edge position noise; geometric distortion | SIM, EXTRACT | already partly modelled; extend with curl and bow | the realism check (AUC) |
| Wet, stained, crumpled (compacted bag) | ink smear, wrinkles, colour shifts | SIM, EDGE | stain blobs, wrinkle displacement fields, local blur; heavy augmentation | accuracy per damage level |
| Several sheets fed together, staples | strips stuck or overlapping; tears near staples | SIM, EXTRACT | overlapping-strip segmentation; staple-tear damage | segmentation errors |

## Document content

| Condition | What it breaks | Owner | Handling | Measured by |
|---|---|---|---|---|
| Round official stamps (pečat), signatures, handwritten dates | OCR confusion; but strong cross-strip evidence (circles, ink colour) | SIM, EDGE, TEXT | overlay synthetic stamps (blue/violet rings with text) and signatures; edge model sees colour; OCR ignores non-text ink | accuracy on pages with and without stamps |
| Near-identical templates, the same letterhead on every page | edges match across different documents | EDGE, SOLVE, EVAL | report errors on template pages separately; text evidence (dates, numbers) breaks ties | accuracy on the template subset |
| Duplicate copies (original plus photocopies) | two equally valid neighbours for each strip | SOLVE, EVAL | detect near-identical strips; merge or keep both copies; count a twin's neighbour as correct content | duplicate-detection rate |
| Tables and ruled lines | strokes ambiguous along rules | EDGE | already a hard case; stratify | accuracy on table pages (65 flagged) |
| Double-sided print, show-through | back text bleeds through; two faces available | SIM, EDGE | show-through model; if backs are scanned, match both faces | accuracy with and without back faces |
| Faded fax, dot-matrix, low toner | weak ink at edges | SIM | ink-density and dot-pattern degradations | accuracy per ink level |
| Pages fed sideways | cuts run along text lines, not across | SIM, EXTRACT | detect cut direction per strip (text-line orientation); route to the horizontal-cut path | direction-detection accuracy |

## Capture and the bag itself

| Condition | What it breaks | Owner | Handling | Measured by |
|---|---|---|---|---|
| Strips overlapping on the scanner, cut off at the edge | segmentation merges or truncates pieces | EXTRACT | multi-strip segmentation with overlap detection; flag truncated pieces | segmentation precision and recall on simulated scan sheets |
| Phone photos instead of a scanner | perspective, uneven light, lower resolution | SIM, EXTRACT | perspective and illumination models; rectification | accuracy vs capture mode |
| Mixed widths (several shredders) | width becomes a clustering cue, not a constant | SIM, SOLVE | mixed-width bags; width as a feature for grouping | accuracy on mixed bags |
| Junk: unrelated paper, cross-cut confetti, envelopes | distractors | SIM, SOLVE | distractor pieces; the solver leaves them unjoined | false-join rate on distractors |

## Reporting rule
Every result table reports clean and damaged conditions separately, and states
whether the shreds are real (D1–D3) or simulated (all Serbian sets).
