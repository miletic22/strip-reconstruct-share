# Model 1: model card

Model 1 puts strip-shredded pages back together: which strips belong to which page, in what
order, and how sure it is of each join. It is a set of small models plus a solver; this card
covers every weight file Model 1 ships.

**All Serbian results are on simulated shreds.** No real shredded Serbian page has been run
yet. Single-page results on real shreds come from public English and Portuguese benchmarks.
Every 95% interval below covers sampling of pages or documents only, not how faithfully the
simulator imitates a real shredder.

## Weight files

**Current pipeline: `models/scale/pipeline_r2.json`** (frozen in `docs/robustness_frozen.md`, every file
with its SHA256). It names the r2 files below; the v1 files after them stay for the earlier results.

| File | What it is | Used by |
|---|---|---|
| `models/deep/edgenet_r2_s0.pt` | EdgeNet r2: same architecture as v1, trained with a different simulated shredder for every page (one profile per page, R = 2). Seed 0. | current pipeline (normal feed), single page |
| `models/deep/edgenet_r2_s1.pt`, `edgenet_r2_s2.pt` | EdgeNet r2, seeds 1 and 2 | seed comparisons |
| `models/deep/calibration_r2_s0.json` | Its join calibration | current pipeline |
| `models/deep/edgenet_r2_s0_sidewaysonly.pt`, `calibration_r2_s0_sidewaysonly.json` | r2 fine-tuned for sideways feed, and its calibration (`edgenet_r2_s0_sideways.pt` is the intermediate step) | current pipeline (sideways feed) |
| `models/scale/pile_contour_cal_r2_{normal,sideways}.json` | Contour calibrations refitted with flips on | current pipeline |
| `models/scale/pile_join_cal_r2_{normal,sideways}.json`, re-scorers in `models/scale/oof/` | Join calibrations fitted on out-of-fold dev solves, and the cross-fitted re-scorers | current pipeline |
| `models/deep/edgenet_s0.pt` | EdgeNet v1: embeds the ink just inside each cut edge; two edges that belong together score high. Two small CNNs, one per cut side (plain conv blocks, no residual connections, 951,489 parameters), 64-dim, self-supervised. Seed 0. | single page, normal-feed piles, Model 2 (`--order stage1`) |
| `models/deep/calibration_s0tta.json` | Turns EdgeNet scores (with mirror test-time augmentation) into calibrated join log-odds. The paper's calibration. | single-page benchmarks |
| `models/deep/calibration_s0.json` | Same procedure, the default of `strip.scale` | normal-feed piles |
| `models/deep/edgenet_s0_sidewaysonly.pt` | EdgeNet fine-tuned for pages fed into the shredder sideways (cut parallel to the text lines) | sideways piles |
| `models/deep/calibration_s0_sidewaysonly.json` | Its calibration, fitted on sideways validation pages | sideways piles |
| `models/feed_net.pt` | Feed detector: small CNN that reads letter orientation in windows of a strip and says whether its page was fed normally or sideways | `large_piles/solve_pile.py` |
| `models/scale/pile_contour_cal.json` | Logistic that turns pooled cut-contour similarity into a log-likelihood ratio | `large_piles/pile_contour.py` |
| `models/scale/pile_rerank_normal.joblib` | Gradient-boosted re-scorer of shortlisted pairs (9 features incl. edge roughness), normal feed | normal-feed piles |
| `models/scale/pile_rerank_sideways9.joblib` | Same, sideways feed (9 features) | sideways piles |
| `models/scale/pile_join_cal_normal.json`, `pile_join_cal_sideways.json` | Platt map from a pile join's margin to a calibrated score, one per feed, fitted on the dev piles (`docs/pile_join_calibration.md`) | `large_piles/run_pile.py`, `solve_pile.py` |
| `models/scale/pile_rerank.joblib` | Earlier sideways re-scorer (7 features, no roughness); kept to reproduce the third sideways test run only | – |
| `models/deep/rhythm_s0.pt` | Line-rhythm model for sideways pages: when a cut runs between text lines and neither edge carries ink, it scores whether two strips' row profiles fit the page's line spacing | sideways single page (test C 94.7%) |
| `models/deep/edgenet_s1.pt`, `edgenet_s2.pt` | EdgeNet v1, training seeds 1 and 2 (same recipe as seed 0) | the 3-seed single-page results |
| `models/deep/calibration_s1tta.json`, `calibration_s2tta.json` | their calibrations (mirror TTA), same procedure as `calibration_s0tta.json` | the 3-seed single-page results |
| `models/deep/edgenet_s0_sideways.pt` | intermediate: EdgeNet after the mixed-feed fine-tune, before the sideways-only step | `TRAINING.md` §3 only |
| `models/sideways/contour_cal.json`, `comb2_edge_rhythm_contour.json` | contour calibration and the logistic that combines edge, rhythm and contour evidence for sideways single pages | sideways single page (test C) |

How each was made: [TRAINING.md](TRAINING.md). Data: [DATA.md](DATA.md).

## Intended use

- Reassembling pages from a strip-cut shredder (strips about 4 mm wide), printed office
  documents, Serbian Cyrillic or Latin, for an examiner who **checks the uncertain joins**.
- The output is a page order with a probability per join and a review queue, least confident
  first. It is a lead for a person to verify, not evidence on its own. On single pages the
  probabilities are calibrated (below). In large piles the join score is a review rank. After
  calibration (`docs/pile_join_calibration.md`) it gives the expected share of wrong joins over a
  single-feed pile, but it is over-confident on the least confident joins and on mixed-feed piles.

## Out of scope

- Cross-cut (confetti) shredders, burned or wet paper, handwriting-only pages.
- Using a reconstruction as evidence without a person confirming the joins the system flags,
  and without the per-join probabilities and a chain-of-custody record.
- Material the user is not lawfully allowed to hold.

## Input scans

Every model was trained on simulated 300 dpi scans, and the pixel constants that follow them
(edge bands, contour windows, page widths, the feed detector's blank threshold, EdgeNet's
shift range) are in 300 dpi pixels. `strip.pieces.load_dataset` therefore reads each scan's
resolution and resamples it to 300 dpi before anything else sees it:

- from the manifest: the piece's own `"dpi"`, else `scenario.dpi` (a number, or `[x, y]`);
- else from the image file's density (JPEG JFIF, PNG, TIFF); densities under 150 are taken
  as software defaults (72, 96) and ignored;
- a manifest value the image file contradicts by more than 2% is refused;
- with no resolution at all the load is refused. `STRIP_ASSUME_DPI=<dpi>` (or
  `load_dataset(..., assume_dpi=...)`) states one explicitly.

Resampling from 600 dpi gives the same strip lengths and blank-strip decisions as a
300 dpi scan of the same page (`tests/test_scan_dpi.py`). Accuracy on resampled scans has
not been measured separately.

**Backing.** Training scans have black ink on a matte blue card (38, 72, 150). Each piece's
backing is measured from its border (`Piece.background`). Within 12 RGB units of the
calibrated blue, EdgeNet's input is computed with the calibrated value, exactly as in
training. Further away, it uses the measured backing and `load_dataset` warns: the edge
model has only been validated on blue. A backing close to the paper (white) or dark and
colourless (black, grey) is refused, because then the cut edge cannot be told from paper or
from ink cut at the edge.

**Coloured ink.** EdgeNet was trained on black ink only. Its input
(`deep.bands.ink_map`) keeps dark coloured ink, but ink of the backing's own colour
right at the cut (blue ballpoint, blue stamps on the blue card) is taken for backing,
because the scan cannot tell them apart. Joins that rest only on blue ink cut at the edge
are therefore weaker than joins on black ink. This has not been measured.
`Piece.ink` (black ink only) drops all coloured ink. The blank rule, the feed detectors and
the page signatures read `Piece.ink_any` instead: dark ink of any colour more than 4 px
from a cut or an end, where the backing cannot show except through holes. On simulated
dev strips (black print, plus coloured text in some source PDFs), 1.5–2.7% of strips
change from blank to inked (the ones inspected hold blue or green print), and the feed detector's call
flips on 0.2–0.3% of strips.

## Results

### Blind test on new documents (current pipeline)

500 Serbian government documents (250 Cyrillic, 250 Latin; 895 pages) collected after the
freeze, shredded in simulation under nine settings (the tuned simulator, all parameters
halved, all doubled, and the six random profiles of the dev piles) into 36 heaps of
10,600–14,400 strips, half upside down, blank strips kept. Blind to the documents, not to
the shredders. Design: `docs/fresh_docs_test.md`; results: `docs/fresh_docs_results.md`.

| | Value | File (`results/`) |
|---|---|---|
| Joins right, all heaps (heaps and documents resampled) | 94.0% (93.4–94.5) | `fresh_docs_review.json` → `overall` |
| True joins found | 90.9% (90.1–91.6) | same |
| Joins right per setting | 79.7% (all parameters doubled) to 98.1% | `fresh_docs_model1.json` |
| Mean of the six random profiles | 95.4% (92.8–97.2) | `fresh_docs_review.json` |
| Joins between two inked edges / with a blank edge (26% of joins) | 98.4% (ECE 0.7%) / 81.0% (ECE 9.8%) | same |
| Review for 99% per heap, least confident first | median 3.9% (0.9–17.3%, six settings of nine) | same |
| Heap 1 (one 1.2 × 1.1 m sheet in 300 long strips): found without the sheet / without 303 random strips | 87.9 → 95.3% / 87.9 → 87.5% (`m1`) | `fresh_docs_heap1_controls.json` |

Joins with a blank edge carry no evidence and are over-confident; harsh shredders and very
long strips mixed with normal ones are the other weak points.

### Single page, current edge model (r2, seed 0)

| Set | Accuracy | Paired difference vs best published (95% CI) | Source |
|---|---|---|---|
| S-MARQUES (real) | 97.7% (published best 96.8%) | +0.9 (−0.1, 2.1) | `results/h2h_final.json` |
| S-ISRI-OCR (real) | 98.5% (published best 95.4%) | +3.1 (1.5, 5.5); +1.3 (−0.5, 3.4) vs the published model re-run | same |

Calibration and review shares below are for v1 and have not been re-measured with r2.

### Single page, previous edge model (v1) (one page's strips at a time)

| Set | Accuracy | Source |
|---|---|---|
| S-MARQUES (real shreds, third party) | 97.8 ± 0.3% over 3 training seeds (published best 96.8%) | `results/seeds_summary.json` (`single_page/eval_seeds.py summary`) |
| S-ISRI-OCR (real shreds, third party) | 97.6 ± 0.6% over 3 seeds (published best 95.4%) | same |
| Calibration error (seed 0) | 1.8% (S-MARQUES), 1.5% (S-ISRI-OCR) | `results/posterior_learned.json` |
| Review needed for 99.9% join precision (seed 0), least confident first | 26–41% of joins: S-MARQUES 41%, S-ISRI-OCR 36%, Serbian simulated test 26%; S-CDIP (D3, a dev set here) 93% | `results/review_complete.json`, `results/review_queue.json` |
| Sideways feed, simulated test set C (105 pages, 14 documents) | 94.7% (93.7–95.4 over documents). Page given: the strips of each page are known, as in the benchmark protocol. All 14 documents also appear in the earlier tests A and B (on other pages), and 5 documents give 75 of the 105 pages | `results/sideways_testC_single_page.json`, `docs/sideways_results.md` |

The single-page edge model never saw the benchmarks in training. The review rule was chosen
on a pool that includes D3 (S-CDIP), as the paper states.

### Large piles, previous edge model (v1)

Held-out test piles, 193 pages each, edge-calibrated simulator. The reported runs used settings
frozen on separate dev piles and committed before the run. The first two sideways test runs
(31 Oct, 03:14 and 03:20) came before the sideways dev pile was built (10:37); every test
evaluation is listed in `docs/test_evaluations.md`. Intervals: resampling whole pages
(`large_piles/pile_ci.py`, 2,000 resamples). Files: `results/pile_*_test.json` and `results/pile_*_ci95.json`.

| Pile | Strips | Joins found | Joins right | Review for 99.9% precision |
|---|---|---|---|---|
| Normal feed | 10,664 | 96.1% (95.6–96.6) | 98.5% (98.2–98.7) | 4.2% (3.4–5.4) |
| Sideways | 13,823 | 92.6% (92.1–93.1) | 98.3% (98.1–98.6) | 11.5% (10.3–13.6) |
| Mixed feeds | 12,274 | 90.8% (89.9–91.5) | 96.6% (96.1–97.0) | 13.4% (11.0–15.6) |

The sideways test pile was scored five times and the normal pile twice (`docs/test_evaluations.md`).
The mixed pile reuses the strip images of those two piles, so it is not an independent test.
Later runs on the same pile are less independent than a first run.

What these intervals do not cover:

- **Simulator settings.** Every set built with the v2 simulator (training set train2, both dev
  piles, all three test piles, sideways test C) uses the same physical settings with no
  per-page spread (`param_spread = 0` in each `generator_params.json`), although
  `src/strip/shredder.py` says test sets should use 0.6. The pile and test C numbers are
  therefore measured at exactly the simulator settings the pile models were fitted on.
- **Blank strips.** About 20% of strips carry no ink, and 15–16% of true joins are between two
  blank strips. Only the simulated cut contour can place those joins (blank–blank joins found:
  89% normal, 91% sideways). The `*_inked` fields in the pile result files equal the overall
  values, because blank detection is switched off in the frozen settings (`blank_ink = -1`).
- **Orientation of whole pages.** Joins are scored in either reading direction. The system does
  not decide which way up a whole page is, so strict accuracy (orientation also right) is
  0.44–0.47; with each chain turned upright it would be 0.88–0.94 (`results/pile_orientation.json`).
- **Solver time.** Re-solving the sideways pile with LKH limits of 5, 20 and 60 s gives joins
  found 92.6%, joins right 98.3% and review 11.2–12.3%, all inside the intervals above;
  a second 20 s run differs from the frozen solution in 117 joins
  (`results/pile_time_limit.json`).
- **Dev piles.** The dev piles are built from train2 pages, which also fitted the contour
  calibration and the feed detector, and 72 of their first 100 pages are in the EdgeNet v1
  training cache. Their scores are in-sample for those models.

### Feed detector (`models/feed_net.pt`)

Share of inked strips whose feed it gets right (`results/feed_net.json`):

| Set | Feed | Accuracy |
|---|---|---|
| Test, single pages | normal | 97.8% |
| Test, single pages | sideways | 98.9% |
| Test piles | normal (`sr_pile10k`, older simulator) / sideways | 97.5% / 99.7% |
| Mixed test pile, per inked strip | both | 95.9% (413 misrouted) |

Most misses on normal strips are table rules, which look like text lines on their side.
With perfect routing the mixed pile would reach 94.8% joins found
(`results/pile_mixed_v2_oracle_routing.json`), so routing costs about 4 points.

## Known limitations

- **Simulator dependence.** Cut tear, ink loss and scanning come from `src/strip/shredder.py`,
  tuned to real cut edges of the D2/D3 benchmarks. Whether real Serbian shreds look the same
  is the largest open question. A blind physical test is written
  (`docs/physical_protocol_shredder.md`) but not yet run.
- **Calibration per shredder.** Probabilities hold on the benchmarks but not on shreds that
  look different from the training ones. A case should start by shredding and scanning a few
  known pages on the same shredder and refitting the calibration.
- **Page grouping is weak on sideways piles** (page ARI about 0.5); pages come out in about
  4–6 pieces each.
- **Near-duplicate templates.** Seven Serbian test pages near-duplicate training templates;
  the paper reports accuracy with and without them.
- **Torn or folded strips** are handled on a best-effort basis only.
