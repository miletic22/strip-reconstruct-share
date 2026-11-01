# Stage 2 on real shreds: development run (addendum to physical_protocol_shredder.md)

Purpose: measure what simulation cannot tell Stage 2 (the readable page image) and
give it real training and checking material, without touching the final test.
Everything about printing, shredding, scanning and building the dataset follows
`physical_protocol_shredder.md`; only the differences are listed here.

## What is printed

`uv run python model2_readable_page/reports/make_stage2_print.py --out data/stage2_print`
writes `data/stage2_print/duplex.pdf` (26 sides = 13 sheets) and `registry.json`:

- **3 calibration sheets** (A4). Hairlines every 5 mm across the page cross every
  cut: they show each strip's lengthwise shift and stretch directly. Slanted lines
  of slope 1 and 3: paper lost at a cut shows as a jump of slope × lost width, so
  the kerf is measured on real paper (the simulator assumes about 1.6 px at 300 dpi).
  A 1 mm ruler. Serbian Cyrillic and Latin text and numbers in Times New Roman,
  Arial, Verdana, Georgia and Courier New at 8–14 pt: letter shapes after a real cut,
  for font-aware filling and as a readability chart.
- **10 dev pages** from the held-out (EdgeNet validation) documents, portrait, at
  most 2 per document. Several are the same pages as the simulated kill-test set
  (`runs/stage2/kill_dev`), so real and simulated shreds of one page can be compared
  directly. The `data/sr_gov_pdfs/test` split is not used: it stays for the final
  blind run.

Every sheet gets the position code on its back, so after shredding each strip's
page and exact x range are known (ground truth on the paper itself).

## Differences from the main protocol

1. Print duplex, flip on long edge, 100% scale. Keep `pack.json` (SHA-256 of every
   file) with the registry; the custodian holds both.
2. Shred the 13 sheets on the shredder used for casework (record make, model,
   nominal width). Calibration sheets too: they are the measurement.
3. Scan fronts and backs exactly as in the main protocol at **300 dpi** (what Stage 1
   expects). If the scanner allows it, also scan every front sheet at **600 dpi** and
   keep it as `scans600/front_NNNN.png`: the raw material for measuring the cut and
   for any later higher-resolution Stage 2.
4. Build with `physical_scans build` as usual. Then run Stage 1 on the pieces as in
   casework and hand its outputs (order, orientation, shifts) to Stage 2; Stage 2
   gets nothing else.

## What it answers

- Real paper lost per cut, real stretch and skew (calibration sheets), compared with
  the simulator's settings.
- Whether Stage 2's alignment and filler, trained on simulation, hold on real strips:
  readability of the dev pages against their originals, by blind readers.
- Whether the red fill stays faithful on real cut damage (red strokes checked against
  the original page).
