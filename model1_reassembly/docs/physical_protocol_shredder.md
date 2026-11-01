# Physical blind test: strip-cut shredder

Status: documented option, not currently scheduled. The realism evidence for the
simulated Serbian sets is `model1_reassembly/single_page/calibrate_shredder.py` (runs/calibrate_shredder.json).
Everything below is implemented and checked end to end in simulation.

The numbers we publish must come from real paper through a real shredder, scanned
and solved by people who never see the ground truth. This protocol makes that
possible with a ground truth that is printed on the paper itself, on the side the
solver never receives.

Code: `src/strip/datasets/physical_scans.py`. Simulator twin: `src/strip/shredder.py`
(`--per-scan 8 --backs true` produces the same files a real run produces, and
`physical_scans selftest` checks the whole chain against known truth).

## Roles

| Role | Sees | Does |
|---|---|---|
| Custodian | source PDFs, `registry.json`, back scans | prints, keeps the registry and the back scans, builds the ground truth, scores |
| Operator | paper only | shreds, mixes, lays out, scans fronts and backs |
| Solver | `manifest.json` + `pieces/` (fronts only) | reconstructs, hands in `solution.json` |

The solver is never given `registry.json`, back scans, `ground_truth.json`,
`build_report.json` or the flatbed scans (the flatbed layout would leak which
strips were shredded together). The custodian commits to the solution file's
SHA-256 before revealing the ground truth.

## How the ground truth works

Every page is printed **duplex, flip on long edge**. The front is the document.
The back carries a position code in light grey bars (62% reflectance, so it does
not count as ink at the solver's threshold and barely shows through):

- **x code**: 9 bands, one per bit of a reflected Gray code over 0.5 mm cells
  across the page width. Any vertical strip carries the codes of the cells it was
  cut from, so its back tells its exact x range on the page, to about 0.5 mm. Gray
  code means a misread at a cell boundary is off by one cell, never by many.
- **page code**: 12-bit page number + CRC-4, as full-width bars, so every strip
  carries it.
- **reference bands**: a 4 mm black band, a 3 mm white gap and a 2 mm end mark fix
  the reading direction (which end of the strip is the page top) and the
  black/white threshold for that strip.
- The whole block (~117 mm) is printed twice, at 15 mm and 150 mm from the top. A
  strip is accepted only if every readable copy passes the CRC and the copies
  agree. Fits A4 and US Letter.

Because the duplex back is a mirror image, front x = page width − back x. Duplex
registration error (often 1–2 mm) shifts every strip of a page by the same amount,
so the order of strips is unaffected; the build step reports it anyway.

Missing pieces are found from the x ranges: a hole wider than half a strip between
two decoded neighbours becomes a missing slot, and the pair across it is scored as
a `gap`.

### Linking a back to its front

Fronts and backs are scanned as a **sandwich**: strips between two clear sheets
(overhead transparencies), the blue card on top. Scan, turn the sandwich over
left-to-right, put the blue card on top again, scan the same sheet. Sheet *i* of
the backs therefore holds the strips of sheet *i* of the fronts, mirrored left-right.

Within a sheet each back is linked to its front by the shape of its torn edges:
both long edges, high-passed (a 25 px Gaussian removes bow and skew), correlated
over a ±60 px shift and both ways of turning a strip over. The fray is unique to
each strip, like a fingerprint; in simulation the correct link scores ≈0.85 and the
best wrong one ≈0.3. The mirrored position on the glass is used as a prior (±15% of
the bed width). The Hungarian assignment is reported per sheet with its score and
its margin over the runner-up (`build_report.json`); links under 0.5 are left
unlinked, and their pieces still go to the solver but carry no truth (scored as a
separate unknown page, so they can only cost accuracy, never add it).

Orientation (`flipped`) comes from the back: the reference band says which end of
the back is the page top, and the link says how the strip was turned over.

## Materials

- 100–200 pages of real Serbian official documents (Cyrillic and Latin), the
  `data/sr_gov_pdfs/test` split. Never pages used for training or tuning.
- A strip-cut shredder. Record make, model and nominal strip width (4 mm, 5.8 mm,
  6 mm are common); run each width as its own test set.
- A laser printer with duplex, plain 80 g/m² office paper.
- A flatbed scanner, 300 dpi colour, PNG or JPEG quality ≥ 95, all auto-correction
  off (no auto-crop, deskew, descreen or colour restoration).
- Matte saturated blue card (close to RGB 38, 72, 150) the size of the glass, and
  two clear A4 sheets (or one A3 sheet folded) for the sandwich.

## Steps

1. **Print.** `uv run python -m strip.datasets.physical_scans backs data/sr_gov_pdfs/test print/`
   writes `print/duplex.pdf` (front, back, front, back, …) and `print/registry.json`.
   Print duplex, flip on long edge, at 100% scale (no "fit to page"). Check one
   sheet against a window: the grey bands must sit behind the page.
2. **Leak check (once per printer/paper).** Print two coded sheets, scan their
   fronts on the blue card, cut them with scissors into strips and run
   `physical_scans leaktest` (step 8 explains). The back code must not be measurable
   from the front. If it is, lighten `BAR_GREY` and reprint.
3. **Shred.** Feed pages one at a time, top edge first, as a person disposing of
   records would. Note pages that jammed. Do not straighten, iron or sort the
   strips. Shred in batches of about 20 pages and empty the bin between batches.
4. **Mix.** Tip the bin out and mix by hand. From here, nobody knows which strip
   is which.
5. **Scan fronts.** On the lower clear sheet lay 6–10 strips roughly parallel to
   the long side of the glass, ≥ 5 mm apart, whichever side up and whichever end
   first (pick strips at random; turn some over). Cover with the second clear sheet
   and the blue card. Scan as `scans/front_0001.png`, `front_0002.png`, …
6. **Scan backs.** Lift the sandwich without letting strips slide, turn it over
   left-to-right, blue card on top, scan as `scans/back_0001.png` with the same
   number. Then the next sheet.
7. **Build.** `uv run python -m strip.datasets.physical_scans build scans print/registry.json data/phys_<shredder>`
   segments every front and back, links them, decodes the backs, and writes the
   dataset: `pieces/` from the fronts only, `ground_truth.json` from the backs,
   and `build_report.json` (links, scores, margins, undecoded pieces and why).
   Inspect every link with a margin under 0.2 and every undecoded piece by eye:
   the report lists them by sheet and segment.
8. **Leak test on the real set.** `uv run python -m strip.datasets.physical_scans leaktest data/phys_<shredder> print/registry.json`
   compares the paper brightness on the fronts over page-code bars that are 1 with
   bars that are 0, against a null from the same pieces read with random wrong codes
   (page content alone varies with height). It must report "no measurable leak"
   (permutation p ≥ 0.01). The test needs dozens of pages to have power: in a
   two-page simulation, 5% show-through moved the statistic by 2.3 grey levels
   against a null sd of 3.9. A solver that could read the code through the paper
   would score perfectly for the wrong reason.
9. **Hand over** `manifest.json` and `pieces/` only. The solver writes
   `solution.json`; the custodian scores it with `uv run strip-evaluate`.

## Checks before trusting a run

- `uv run strip-baseline oracle` on the built dataset scores 1.000.
- Every page's decoded strips cover the page width without overlaps larger than
  the fray (≈ 0.5 mm); overlaps mean a wrong link.
- Pieces per page ≈ page width / nominal strip width.
- `python -m strip.datasets.peek <dataset> runs/peek_phys.jpg` shows readable pages
  when the pieces are stacked in ground-truth order. Look at it.
- Simulated dry run first: `uv run python -m strip.shredder <pdfs> data/sim_phys --per-scan 8 --backs true --flip-prob 0.5`
  then `physical_scans selftest data/sim_phys` must report page, flip and
  neighbour agreement of 1.0 (a few undecodable slivers under 2 mm are expected).

## Known limits

- Slivers narrower than about 2 mm (the page margins at the start or end of a
  feed) may not decode; they become unknown pieces.
- If two strips touch on the glass the segmenter merges them; `segment_scan`
  flags pieces wider than 1.8× the median (`maybe_merged`). Re-lay and rescan.
- Pages fed crooked by more than a few degrees give strips whose x range changes
  along the length; the decoder reads each code copy separately and reports the
  spread (`x_spread_mm`).
- The code assumes pages no wider than 256 mm and at most 4,095 pages per run.
