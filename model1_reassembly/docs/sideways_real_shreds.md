# Real sideways-fed shreds: procedure

This is the evidence that does not depend on the simulator or on us. Every sideways number before this
procedure has been run is a simulator number.

## Kit

```bash
uv run python model1_reassembly/physical_tests/make_sideways_print.py 24
```

It writes `runs/physical/sideways_print.pdf`, 24 sheets with a page on the front and a code on the back,
and `runs/physical/sideways_print.key.json`. The pages are a seeded sample from the held-out test
documents.

**What the back carries:**
- 8 vertical bars between two guard bars. They cross every strip and give the sheet number in binary: a thick bar is 1, a thin bar is 0.
- Two diagonal lines. Where a strip crosses them gives its position on the page.

## Steps

1. **Print duplex on plain white A4,** flipping on the long edge, at 100% scale. Use 100 g/m² paper or
   heavier, so the back does not show through on the front scan. Hold one sheet up to a lamp: if the bars
   are visible, use heavier paper.
2. **Shred** each sheet **fed sideways**, long edge first, so the cuts run along the text lines. Use a
   strip-cut shredder with an opening of at least 297 mm. Use at least two different shredders, 12 sheets
   each, and note the model and nominal strip width of each. Keep each shredder's strips in their own bag.
3. **Scan the fronts.** Lay the strips of one bag, text side up, on the scanner at 600 dpi in colour,
   with a dark backing. The repository's blue-backing convention is fine, and so is black. Order and
   orientation do not matter, but keep strips from touching. Save the scans as `front_<bag>_<n>.png`.
4. **Scan the backs.** Flip the whole layout over without changing where the strips lie. Lifting the
   backing sheet with a second sheet on top works. Scan again as `back_<bag>_<n>.png`. The back scan is
   the front scan mirrored, which is how `strip.duplex` pairs fronts with backs.
5. **Write down anything unusual:** jams, strips torn across, strips lost.

## Evaluation (once scans exist)

- The solver gets only the front scans.
- The evaluator decodes each strip's sheet number from the bars and its position from the diagonals,
  then scores the solution with the protocol's measures (`model1_reassembly/docs/sideways_protocol.md`).
- The decoder is not written yet. It will be written and checked on the first scans before any solver
  output on them is read.
