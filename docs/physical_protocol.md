# Physical test protocol

Synthetic strips are for development. These are the steps to produce the test
set that real numbers come from.

## Materials
- 20–40 pages of mixed real documents (letters, forms, reports), printed on
  plain office paper. Keep the source PDFs: they are the ground truth.
- A guillotine or rotary paper cutter.
- A flatbed scanner and a sheet of matte, saturated blue card for the backing. Blue separates by colour from both white paper and black ink; a black backing makes letters cut at the edge indistinguishable from the background.

## Steps
1. **Mark the pages.** On the back of every page, in pencil, write a page
   number and a short line every few centimetres down the edge. The ground
   truth is read from the backs after scanning the fronts, so the person
   reconstructing never sees it.
2. **Cut.** Square the stack and cut it into strips about 20 mm high. For the
   stack-cut case, cut the whole stack at once. For the individual-cut case,
   cut each page on its own.
3. **Mix.** Mix all the strips. The person who cuts should not be the person
   who scans or solves (that is the blind test).
4. **Scan the fronts.** Lay the strips on the blue card, roughly horizontal,
   with gaps of 5 mm or more. Scan at 300 dpi colour, saved as PNG or as
   JPEG at quality 95 or higher. Strips in any orientation are fine.
5. **Scan the backs.** Same layout, flipped, so each strip's pencil marks give
   its page and position.
6. **Record ground truth.** Convert the back-scan annotations into
   `ground_truth.json` in the same contract as the generator. The script for
   this is not written yet.

## What this tests that synthetic data cannot
Real blade drift and burr, fibre tear, curl and shadows at strip edges, toner
behaviour at the cut, scanner lighting, and several pieces per scan (so piece
segmentation is tested too).
