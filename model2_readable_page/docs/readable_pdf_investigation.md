# From reassembled strips to a readable PDF: investigation

Status: investigation and design only. Nothing in `src/`, `runs/` or `paper/` was changed. The one new code is a probe, `model2_readable_page/core/cut_cost.py`; its images and text are in `model2_readable_page/out/` and should not be committed. Date: 29 Oct 2026.

## 0. Bottom line

1. **Kill test run (29 Oct, §6.1): off-the-shelf OCR fails on 4 mm strips, and alignment is not the reason.** On 29 deployment-like simulated Serbian pages in true order, no page reaches word recall 0.90 under any placement. Even an oracle placement (each strip registered to the clean render) reads at a median of 0.34, against 0.99 for the clean page. Today's `compose` is at 0.30. The binding limit is letters damaged at the cuts, with a cut about every 4 mm. Real D2 shreds (about 11 mm strips) read at about 0.80 (§3.5), so strip width decides whether a text layer is feasible with standard OCR. *(Superseded first reading: an earlier 3-page probe blamed alignment. Alignment matters, see §6.1, but it is not what keeps 4 mm pages unreadable.)*
2. **Recommended architecture: image first, OCR as an index.** The image layer is built only from the original scan pixels. Each strip is placed by a recorded rigid transform; nothing is inpainted. Missing strips are shown as marked gaps. A separate invisible text layer comes only from OCR of those pixels. Each word carries a confidence that combines the OCR's own confidence with the Stage 1 probability that every join the word crosses is right. Language-model output (correction or fill-in) never enters the court version. In the investigator version it is a separate, visibly labelled layer.
3. **Kill test outcome:** killed for architecture A with standard engines at 4 mm. Pivot as §6 planned: a recogniser trained on simulated cut-damaged Serbian lines, judged against the same 29-page set (§6.1). The image layer (A without a text layer) is unaffected and still worth building. **Text layer, leak-free (30 Oct, §6.4):** a small recogniser trained on simulated cut-damaged lines from training documents only (the first pilot had the dev documents in its training data; its numbers are superseded) reads the 29 dev pages end to end (EdgeNet shifts, lines found on the composed page, luminance) at median word recall 0.66, against 0.34 for Tesseract at its best; within 1 edit 0.93 against 0.71; 1/29 pages reach 0.90. On PDF line boxes with oracle placement plus 2.5 px jitter: 0.76 (Tesseract 0.26). **Page image (§6.4):** an A4 page frame, a per-strip stretch fit and a learned gap filler that draws added ink in red; Stage 1 output feeds it directly.
4. **Final result, frozen test (30 Oct, §6.5).** Phase 1 → Phase 2 back to back on a fully mixed pile of 25 unseen test documents: document word recall **0.71 (95% CI 0.62–0.78)**, against 0.22 for Tesseract on today's page. On the 10k-strip pile of the same documents: 0.78 (0.74–0.81). Word correction adds +0.10 (significant); the filler adds nothing measurable to machine reading (it is for the human eye; on real shreds 83% of its red ink is real ink); perfect order would add +0.07. Most misses are reading errors, worst on Latin-script words. 27% of the words shown are false, half of them real words, so the text stays a search index and the red-marked image is the record. A blind-reading pack for people is ready but has not been run.
5. **Ground truth.** The simulated Serbian sets have text ground truth, and word positions can be recovered from the source PDFs. **D1–D3 have no text ground truth in the repo** (`PageTruth.text` is empty for all 180 pages), so the brief's "D1–D3 have OCR ground truth" does not hold as the repo stands (§5.1). **Update:** all 20 D2 pages are now matched to their original ISRI page and its ground-truth text (§3.5), so D2 is a real-shred text test (English only).

What I checked versus assumed is marked throughout. The literature section is from a delegated web scan. I did not open every source myself, so spot-check before citing in the paper.

---

## 1. What Stage 1 hands over (the input contract)

Checked in code: `src/strip/contract.py`, `global_solve.py`, `pieces.py`, `textsearch.py`, `shredder.py`, `model1_reassembly/paper_tools/paper_reconstruct.py`.

**Per pile.** A `contract.Solution` (`solution.json`):

| field | meaning | notes |
|---|---|---|
| `chains: list[list[str]]` | piece ids, each chain top-to-bottom, which is left-to-right on the page after the 90° rotation | Every piece is in exactly one chain. Without `solve_pages`, several pages may share one chain: the harness scores only adjacency. |
| `flipped: list[str]` | pieces the solver turned 180° | Orientation is decided per assembled page. |
| `joins: [[a, b, p]]` | confidence that b directly follows a | `p` is the MCMC marginal (`chain_marginals`) when `Settings.confidence == "mcmc"`, otherwise a Sinkhorn marginal or a squashed margin. **Which one** is a setting, so the PDF stage must record it. |

**Available but not in `solution.json` today** (must be added to the hand-over or recomputed):

- From `page_posterior`: the full marginal matrix `M[i,j]`, `expected_wrong_joins`, `entropy_bound`, `rhat`, `map_mass`. The PDF stage needs `M` to say what the second-best neighbour would have been.
- **Review margins** (`review_order`): the margin is what the person checks first by.
- **Gap flags** (`gap_flags`): `{chain, after, before, logodds, missing}` per suspected gap, with `est_missing` and `unlocated` per chain. These are estimates. The count comes from the width deficit against 210 mm, and the location from the weakest joins.
- **Page grouping** (`solve_pages`/`group_pages`): which chains form one page in a mixed pile. Wrong groupings (a fragment from another page) look like ordinary joins with low probability.
- **Lengthwise shift between neighbours.** It is not part of the contract. `textsearch.edge_shift_fn` turns the edge model's per-pair `shift` into the `compose` convention. This is the most useful extra field for page assembly (§2).
- **Twins, distractors and junk** (`detect_twins`, `distractor_report`): photocopies and non-page pieces, which must not be rendered as page content.

**Per piece** (`pieces.extract`): the upright, deskewed RGB crop, the ink map, per-column top and bottom edge (sub-pixel floats), skew angle (from `minAreaRect`), paper tint, text-line bands and left margin. Deskew already resamples with bilinear interpolation. For the forensic image layer, record the **affine transform from the original scan** rather than reuse the resampled crop (§2.1).

**Where these live today** (from the Stage 1 session, 29 Oct; spot-checked):
- `runs/compat/<set>.npz` (checked: `ids, views_flipped, flips, model, L, llr, S_edge, shift, S_pair, emb_top, emb_bottom`). The per-pair `shift` matrix is what `edge_shift_fn` consumes. The best alternative successor per join is a row argmax of `L`.
- `runs/global_solve/review_<set>.npz` has per-join mcmc, margin and ok, but **no piece ids or page keys**, so it cannot be joined back to strips. Emit p_mcmc afresh with `(page, u, v)` attached. The best alternative's p comes from the MCMC marginal matrix (`post["marginals"][a, :]`).
- `gap_flags` (`global_solve.py:1385`, checked) already gives per-chain `est_missing` and `unlocated`. The Stage 1 session wasn't sure of this; the code has it.
- No code commit or model hash is recorded today. The npz `model` key names the model; hash the `.pt`.
- Add a **blank flag per strip**: ink share < 0.002 (`BLANK_INK`, `model1_reassembly/large_piles/run_pile.py:26`). Blank strips are a large share of the remaining errors.
- Most paper numbers were solved in memory, so `solution.json` exists only for `sr_pile10k`, the legacy `practice_stack` and the ablations. For Stage 2, generate fresh: `python -m strip.global_solve <dataset> runs/compat/<set>.npz runs/stage2/<set>_solution.json`, using the headline compat files (seed 0, no TTA).
- **Shift trust: unvalidated.** The docstring claims it was checked, but no error report exists. It is measurable on the simulated sets: compare the predicted shift with the `y_top` differences of true neighbours in `ground_truth.json`. Expect weakness on blank strips and margins. On D1–D3, `y_top` is approximate, so they cannot validate it.

**What Stage 1 does *not* hand over, and the PDF stage must not pretend it does:**

- A blank strip has no evidence of position. Its place is the solver's guess, and the strip should be drawn as "position uncertain".
- A missing strip has no pixels. Its width is only estimated (the median strip width times the estimated count).
- Torn or folded strips: `solve_torn` exists but is "largely unsolved". The PDF stage should take them only as separately marked fragments.

**Proposed hand-over file** (new, written beside `solution.json`, e.g. `assembly.json`): per page, the ordered `(piece_id, turned)` list. Per join: p_mcmc, margin, the best alternative successor with its p, and the lengthwise shift with its uncertainty. Per gap: the estimated count and whether it is located. Also the settings, code commit and model hashes. This is a small additive change to Stage 1. I did not make it.

---

## 2. Building the page image

### 2.1 Faithful placement, without resampling where possible

- **Use the PDF itself to place strips.** Put each strip's *original scan crop* in as its own image XObject. Apply its rigid transform (rotation, then translation) through the PDF content-stream matrix `cm`, and clip to the paper silhouette. The viewer interpolates when displaying; the stored pixels are the scanner's pixels, byte for byte (hash them). This meets the SWGDE requirement to work on copies, with documented and repeatable processing, more strongly than saving a resampled composite.
- **A raster composite for OCR is a separate, derived artefact.** It is made with documented interpolation, and its parameters are logged.
- **Across the cuts, use sub-pixel x placement.** Strips abut along the cut. The per-column edges from `pieces.extract` give where each strip's paper begins and ends. Place neighbours so their edge curves meet. Do not crop to the median edge as `textsearch.paper_gray` does: that crop throws away the frayed band where half-letters live. A tie-break overlap is better shown as a hairline than hidden.

### 2.2 Up-and-down drift (the bottleneck the probe found)

Checked: `textsearch.compose` aligns each strip to its single neighbour, by ink profile, within `align` px. Its docstring warns that text lines repeat, so the search must stay under half a line pitch. In the probe that pairwise chain slipped by whole lines (picture in `out/crop_truth.png`). Candidates, cheapest first:

1. **Edge-model shift** (`edge_shift_fn`): already computed by EdgeNet and noted as checked against ink-profile alignment. Untested in this probe, because it needs the torch model.
2. **Global least squares over all pairwise shifts** within a page: each strip against neighbours 1–3 away, with robust weights, solved jointly. One bad pair cannot then propagate. The anchored variant in the probe is a crude form of this.
3. **Baseline snapping**: detect text-line baselines per strip (`pieces._text_lines` already finds line bands). Choose shifts that make baselines collinear across the page, with a smooth-drift prior (a feed skew of about 0.35° is a linear trend).
4. **Uncertainty**: keep the posterior spread of each shift. Where it is wide, draw the join as "alignment uncertain", just as for order.

### 2.3 Lighting

- Per-strip lighting gain, offset and gradient is in the simulator (`scan` knobs) and in real flatbed scans.
- For the **image layer: no change**, or at most one global linear map per strip, logged and reversible. Prefer storing the map as metadata and applying it only in the investigator view.
- For the **OCR input**: normalise freely (paper level from the strip's 75th percentile, as `pieces.extract` already does), because the OCR raster is a working copy.

### 2.4 Showing what is not there

- **Missing strips:** a neutral, hatched band of the estimated width, labelled "≈n strip(s) missing (estimated)". An unlocated deficit is shown as a page-level note, not as an invented position.
- **Low-probability joins:** a coloured hairline at the seam, in an optional content group (an OCG, a toggleable PDF layer) beside the image, never drawn into it. Encode p by colour, with the actual p in a tooltip annotation. Mark the top review-queue joins (lowest margin) like the triangles in `paper_reconstruct.py`.
- **Blank strips placed by guess:** an outline with "position not determinable".
- **Mixed-pile fragments** whose page assignment is weak: a page-level warning.

---

## 3. Getting the text

### 3.1 What a cut does to a letter (checked in the simulator)

`shredder.py` models toner loss within `ink_band_px` (2.5 px at 300 dpi) of each cut. In the default preset `ink_loss` is 0.9, with smear and fray on top. At a 4 mm pitch (about 47 px), about 10% of every strip's width is an erosion zone, and every text line is crossed about 45 times. In the probe images, letters at seams lose a stroke: Cyrillic б reads as 6, м as a broken glyph, р loses its bowl. **Assumption to check:** whether real shredders lose as much toner at the cut as the simulator. If they lose less, the OCR cost below is overstated. D1–D3 crops would show this.

### 3.2 The four options

| | (a) OCR on the assembled page | (b) VLM reads the page | (c) OCR, then LM correction | (d) OCR per strip window, merged |
|---|---|---|---|---|
| **Engines** (local) | Tesseract `srp`/`srp_latn` (repo has `models/tessdata`); PaddleOCR PP-OCRv5 Cyrillic and Latin models; Kraken (trainable, no Serbian model found); Surya (lists Serbian; weights under a restrictive licence); docTR has no Cyrillic model we could confirm | Qwen3-VL (Apache-2.0; 4B/8B/32B run under mlx-vlm on Apple silicon), PaddleOCR-VL 0.9B, DeepSeek-OCR, dots.ocr; olmOCR is English-only | (a) plus Vrabac (already in repo) or a larger local model | (a)'s engines on bands of ~3–8 strips (the `textsearch` bands already do this) |
| **Half-cut letters** | Reads the eroded glyph as it is: b→6-type substitutions, low confidence. Errors are local and visible. | Guesses the word from context. Reads well when the guess is right, and **invisibly wrong** when it is not. This is the core risk. | Fixes common words; may "fix" names, numbers and file IDs into plausible wrong ones | Each seam is read in several overlapping windows; a vote can recover a glyph seen whole in one window when alignment is uncertain |
| **Cyrillic / Latin / mixed** | Two models run together mix look-alike letters inside a word. `ocr.normalize_script` already maps each line to its dominant script; that fails on genuinely mixed lines (Latin acronyms in Cyrillic text) | Script switching is reported as a VLM-specific failure; no Serbian evaluations found | Vrabac scores after transliteration to Latin, so it is blind to which script was printed; keep the script from the OCR | Same as (a) |
| **Stamps, signatures, tables, forms** | Needs a layout pass: mask stamps and signatures (coloured ink: the shredder adds blue/violet stamps and blue pen), read tables cell by cell | Tends to read stamp text and to "complete" forms; one benchmark finds models write the expected word instead of the letters shown | No help with layout; may invent values in empty form fields | Narrow windows lose table structure; needs a layout pass on the full page first |
| **Makes text up** | Rarely invents words; it produces garbage instead, which is visible and has low confidence | **Yes, measurably**, worst on degraded or occluded characters (KIE-HVQA, TextHalu-Bench, "Reading or Guessing?") | **Yes, by design**: it is a prior over plausible text. On a lower-resource language open models made text worse (Finnish, "No Free Lunches") | Same as (a), plus merge errors |
| **Per-word provenance** | Boxes, and confidence in hOCR/ALTO | Usually none (some give boxes); confidence is not calibrated | Needs alignment back to OCR boxes | Natural: every reading knows which strips and joins it crosses |

### 3.3 How the options rank for this project

- **(a) and (d) are the evidence path.** (d) is the more novel option and fits the project's calibration theme. A word's reading can carry *P(all joins it crosses are right)* from the MCMC marginals, multiplied with the OCR confidence and then recalibrated on development pages.
- **(b) and (c) are reading aids only.** They are useful to an investigator for a first pass and for proposing hypotheses for gaps. They must be labelled `corrected` or `inferred`, kept out of the image and out of the court version.
- A constrained variant of (c) is defensible as `corrected`: only words with OCR confidence below a threshold, only replacements within edit distance 1–2, and every change logged with before and after. LexBERT did this for Serbian legal text.

### 3.4 Probe result (checked, small)

`model2_readable_page/core/cut_cost.py`. Setup:
- Training set `shred_sr_train_a` (a training role, so no held-out numbers were seen); 3 random pages with more than 20 strips.
- Tesseract 4.1.1 in the Linux VM, with the repo's `srp+srp_latn+eng` traineddata and `--psm 3`. The author's Mac probably runs Tesseract 5, so the levels may differ.
- Ground truth: `page.get_text()`. Reading order differs between engines, so look at the deltas, not the levels.

| page | clean render | true order, `compose(align=12)` | true order, anchored alignment | one adjacent swap |
|---|---|---|---|---|
| ujn_006e240e_p2 | 0.001 / 1.00 | 0.436 / 0.34 | 0.255 / 0.37 | 0.473 / 0.32 |
| cac_b1b2cb40_p1 | 0.008 / 0.97 | 0.328 / 0.29 | 0.828 / 0.17 | 0.380 / 0.29 |
| pi_c36172c2_p1 (1 strip missing) | 0.000 / 1.00 | 0.542 / 0.33 | 0.310 / 0.29 | 0.542 / 0.33 |

Cells are CER / word recall.

Reading the table:
- `align=0` and `align=4` on page 1 were worse still: CER 0.59 and 0.51.
- In the third page's swap control, the swap apparently landed between blank strips: no change.
- **What this shows:** a cut-and-reassembled page in true order is far from readable with off-the-shelf OCR and the current alignment.
- **Two separable causes**, seen in the images:
  - line-pitch slips (fixable by assembly);
  - a residual few-pixel jitter plus cut erosion (needs better alignment or option d, or both).
- **What it does not show:** that any engine is better than another. That is the first real experiment (§4).

---

### 3.5 D2 matched to ISRI ground truth; real shreds in true order (checked)

`model2_readable_page/gap_filler/match_isri.py`. The raw Paixão release (`data/external/ufes_paixao/raw/datasets/D2/description.txt`) names each document (`D001 - Legal08.TIF`, …). Those names are Paixão's, not ISRI page ids, so I matched by text:
- Downloaded the ISRI `bus` and `legal` sets (2B/3A/3B/4B scans plus ground-truth `.txt`, 500 pages, about 70 MB) from the SourceForge mirror `isri-ocr-evaluation-tools-alt` (stated licence Apache-2.0) into `data/external/isri_ocrtk/` (gitignored).
- Put each D2 page together from its raw strips in file order (true order). Each row's paper pixels (from Paixão's masks) are packed against the strip's left edge, so neighbours meet edge to edge. Then Tesseract 5.5.3 (Mac, `eng`, `--psm 3`).
- Picked the ISRI page with the highest recall of ≥3-character words.

| D2 | Paixão name | ISRI page | | D2 | Paixão name | ISRI page |
|---|---|---|---|---|---|---|
| D001 | Legal08 | 9461_009 | | D011 | Legal05 | 9421_005 |
| D002 | Business03 | 8509_001 | | D012 | Legal01 | 9410_006 |
| D003 | Business06 | 8519_001 | | D013 | Business08 | 8524_001 |
| D004 | Business07 | 8520_003 | | D014 | Legal09 | 9462_056 |
| D005 | Legal04 | 9415_015 | | D015 | Business01 | 8502_001 |
| D006 | Business10 | 8541_001 | | D016 | Business05 | 8518_001 |
| D007 | Business04 | 8514_001 | | D017 | Business09 | 8535_001 |
| D008 | Legal07 | 9460_005 | | D018 | Legal03 | 9413_018 |
| D009 | Legal06 | 9421_034 | | D019 | Business02 | 8505_001 |
| D010 | Legal02 | 9412_015 | | D020 | Legal10 | 9462_096 |

Confidence in the matching:
- Every Business page matched an ISRI business page (85xx) and every Legal page an ISRI legal page (94xx).
- The three closest calls were resolved by in-order sequence similarity: D011 0.77 vs 0.53, D012 0.75 vs 0.13, D018 0.48 vs 0.35.
- D018 is the weakest match; check it by eye before using it.
- D001 was also confirmed by phrase search ("Enforcement of Assessments").

What the same run shows about reading real shreds (bag-of-words recall of ≥3-character words; not CER, and not in reading order):
| | median | mean | range |
|---|---|---|---|
| original ISRI 3B scan, unshredded | 0.996 | 0.985 | 0.86–1.00 |
| D2, true order, rows packed edge to edge | 0.80 | 0.81 | 0.66–0.96 |
| D001 only, true order, strips pasted with background whitened (no packing) | — | 0.07–0.10 (psm 3/4/6/11) | — |

- **Geometry at the cut dominates.** Whitening the background left white gaps that split every letter at every cut, and Tesseract read almost nothing. A crude per-row packing took D001 from 0.09 to 0.84. This agrees with §3.4: placement, not the engine, is the first lever.
- **The kill test is close on real shreds.** True order with the crudest placement gives about 0.80, against the 0.90 threshold. There is no vertical alignment and no sub-pixel joins yet, so this is a lower bound for architecture A on English.
- **Caveats.** This is English and a different shredder from the Serbian simulation. The ISRI 3B scan is not the exact print Paixão shredded, but it has the same text. The metric is a set recall, so it overstates readability compared with in-order WER. The D2 levels have now been seen (see §5.1).

## 4. Candidate architectures

### A. Image first, OCR as an index (recommended baseline; court-safe)

Pipeline:
1. Stage 1 hand-over.
2. Joint alignment (§2.2).
3. Build the PDF:
   - image XObjects of the original scans with transforms;
   - gap bands;
   - a join-confidence layer (OCG).
4. Build a separate OCR raster.
5. Run one OCR engine.
6. Add an invisible text layer and an embedded ALTO/hOCR sidecar plus JSON provenance (PDF/A-3 allows embedded files).

- **Pros:** simple, explainable, every word traceable to pixels; the existing OCRmyPDF/hOCR tool chain works. Never use lossy JBIG2 (the Xerox 6→8 precedent).
- **Cons:** CER is bounded by alignment quality; the per-word confidence ignores Stage 1 uncertainty unless step 5 adds it.

### B. Strip-aware reading with join-weighted confidence (A plus option d)

The page image is the same as in A. Text comes from overlapping band windows (the `textsearch` band machinery), read by one or two engines, merged per word position by confidence-weighted vote. For each word, store:
- the strips and joins it crosses;
- OCR confidence;
- p_joins = the product of the marginals of the joins it crosses (or 1 − P(any wrong) from MCMC samples directly; better, because joins are correlated);
- combined confidence, recalibrated on development pages (isotonic or Platt, as for joins).

A word that crosses a doubtful join is flagged even when the OCR is sure. The opposite case is also possible: two alternative orders give two readings, and the second-best reading can be stored as an alternative (ALTO allows `ALTERNATIVE`).

- **Pros:** the text inherits the project's calibrated uncertainty; this is new (we found no prior OCR-on-reassembled-shreds evaluation).
- **Cons:** more compute (bands × engines); merge logic is fiddly at line ends.

### C. Assisted reading layer (investigator only, on top of A or B)

A local VLM (Qwen3-VL 8B/32B via mlx-vlm), or OCR plus a local LM, produces a second transcript. It is aligned to the OCR words. Every difference is tagged:
- `corrected`: the glyph is there and the reading differs;
- `inferred`: no glyph, or a gap or blank region.

It is rendered as a visibly different overlay (coloured, bracketed, in the margin), never in the image and never as invisible searchable text, unless that text sits in a separately named layer. For gaps it can list hypotheses, ranked and labelled as such.

- **Pros:** the most readable; helps search and triage.
- **Cons:** fabrication risk is real and measurable (§5.4). Not for court. Hosted APIs would need the author's permission per the handoff rules; local only by default.

### Court-facing versus investigator-facing

| | Court | Investigator |
|---|---|---|
| Image layer | Original scan pixels, transforms only; hashes of the input scans | Same, plus an optional lighting-normalised view |
| Gaps and doubtful joins | Shown, with p and the method stated | Same, plus alternative orders |
| Text layer | `read` only (OCR of the pixels), per-word confidence | `read` + `corrected` + `inferred`, each in its own layer and colour |
| LM/VLM output | **Absent** | Present, labelled, with the model name, version and prompt |
| Provenance | Processing log: code commit, models, settings, Stage 1 review record (which joins a person checked) | Same |
| Stated limits | A fixed paragraph: the text layer is an aid; the image is the evidence | — |

Why the court version omits LM output entirely:
- SWGDE/ENFSI: operations on copies, documented, repeatable, with validated tools.
- *State v. Puloka* (WA trial court, 2024) excluded opaque AI-enhanced video under Frye.
- Leaving LM output out entirely is easier to defend than labelling it.

**Not checked:** Serbian procedural rules on expert evidence (ZKP) and how a Serbian court treats derived documents. Open question 1.

---

## 5. Measurement protocol (to fix before any test number is seen)

### 5.1 Roles of the sets (checked: which sets have text ground truth)

| set | text GT | proposed role |
|---|---|---|
| `shred_sr_train_a/b/c` (510 pages each) | yes, plus source PDFs → word boxes | **OCR development** (alignment, engine choice, thresholds), in *true* order and in Stage 1 order. Caveat: EdgeNet trained on these, so Stage 1 orders here are optimistic; use them for assembly and OCR only. |
| `shred_sr_dev_damaged` (82 of 588 pages have text) | partial | **Development** for stamps, signatures and damage; calibration of word confidence |
| `shred_sr_test`, `shred_sr_test_far` (59 pages) | yes | **Held-out test**, Stage 1 orders, touched once |
| `shred_sr_test_damaged` (63 text pages) | partial | **Held-out test**, damage |
| `sr_pile10k` (193 pages) | yes | Simulated 10,648-strip mixed pile (4 mm) behind the paper's "Large piles" result; it has a stored `runs/scale/sr_pile10k_solution.json`. Use it for a Stage 2 scale and mixed-pile check (wrong page groupings), not for headline CER. |
| `practice_stack` (24 pages) | yes | Legacy synthetic set (20 mm guillotine strips, 200 dpi), not physical and not in the paper. **Ignore.** |
| D1, D3 | **no** (`text` empty) | Readability only (qualitative), unless text GT is obtained. |
| D2 | **yes, via ISRI** (§3.5; 20 pages, English) | The only real-shred text test. Already seen in true order (§3.5), so either declare it Stage 2 development, or report Stage 1-order numbers on it as held-out and say the true-order level was seen. Author's call. |

### 5.2 Word-level ground truth with positions

From the source PDF, `page.get_text("words")` at the set's dpi gives word boxes in page pixels. The cut x positions per strip are in `ground_truth.json` (`y_top`/`y_bottom` in page pixels). So every ground-truth word can be labelled with:
- the strips it spans;
- whether it lies **wholly inside a missing strip**, **crosses a missing strip**, or **is intact**;
- whether it crosses a join Stage 1 got wrong (for a given solution);
- whether it lies under a stamp, signature or stain (damage masks in `ground_truth.json`).

Score against the stored `pg.text` and against positions. Positional matching avoids reading-order noise: match each hypothesis word to the ground-truth word with the most box overlap.

### 5.3 Measures

- **CER and WER per page, intact regions only**: the headline. Also bag-of-words recall and precision (search usefulness).
- **CER as a function of Stage 1 errors**: per word, error rate split by number of wrong joins crossed (0 / 1 / ≥2). Per page, a regression of CER on the number of wrong joins. Run each page in true order and in Stage 1 order (paired).
- **Calibration of word confidence**: ECE and a reliability diagram of the combined confidence against "word read exactly". Same treatment as the joins.
- **Fabrication rate** (the forensic measure):
  - (i) Words emitted inside a **missing-strip band** or a **blank** region (by box), per 100 gap columns. For engines without boxes: ground-truth words that lie wholly in missing strips and appear in the output, as a share of such words. Anything above 0 counts as fabrication if tagged `read`.
  - (ii) **Planted gaps:** blank out k known strips of a page whose text is known; count recovered "words" that were never visible.
  - (iii) **Number and name fidelity:** exact-match rate on digits and capitalised tokens (file numbers, dates, names), where a plausible substitution does the most damage.
- **Script fidelity**: share of words output in the wrong script.

### 5.4 Statistics (project style)

- Unit = page; pages are clustered in documents. Report the median and the mean.
- Paired differences between methods per page. Wilcoxon signed-rank, plus a **document-level bootstrap** 95% CI of the mean difference.
- Fix the number of comparisons and the primary endpoint in advance:
  - primary: intact-region CER, method B vs A, on `shred_sr_test`, Stage 1 orders;
  - secondary: fabrication rate (i)–(iii) for C vs A, which is expected to be > 0; report it with CI rather than test it.
- Every number goes into `numbers.tex`-style macros with its `runs/` source, as for Stage 1.

---

## 6. Recommended first prototype and the kill test

**Build A, with the cheapest piece of B.** Concretely:
1. joint alignment, comparing `edge_shift_fn` against a global least-squares fit over profile shifts;
2. no cropping to median edges;
3. Tesseract (best models) and PaddleOCR PP-OCRv5 Cyrillic/Latin on the assembled raster;
4. per-word p_joins from MCMC samples;
5. PDF/A-3 output with original-pixel XObjects, a gap and join layer, an invisible text layer, and an embedded ALTO + JSON.

**Smallest experiment** (about 30 training pages, true order, no Stage 1 errors):
- **Kill** if no alignment × engine combination reaches intact-region word recall ≥ 0.90 (CER ≤ 0.10). Then the bottleneck is assembly or cut erosion. Pivot to (d) strip windows and/or retrain a recogniser on synthetic cut-eroded lines (Tesseract fine-tuning or Kraken; the simulator can make unlimited labelled lines).
- **Proceed** if it does. Then repeat on 30 `shred_sr_dev_damaged` pages with Stage 1 orders and check that combined word confidence is calibrated (ECE ≤ 0.05 on development data).

The thresholds are proposals for the author to fix before running.

---

### 6.1 Kill test result (checked, 29 Oct 2026)

Scripts: `model2_readable_page/core/kill_test.py` (placements and scoring), `make_kill_set.py` (the page set) and `shift_check.py` (edge-model shift). Outputs are in `model2_readable_page/out_kill*` (not committed).

**Page set.** `runs/stage2/kill_dev` has 40 pages; 29 are complete and are scored here.
- Pages: the EdgeNet validation documents (as in `make_sr_dev.py`).
- Simulator: the test conditions (`runs/deep/sr_test_4mm`), with blank strips kept so that every page is whole. New seed (202).
- Why not `shred_sr_train_a`, as first planned: it was made with training augmentation (cut ink loss 0.9 against 0.35 in test conditions, scan noise 7 against 2.5), which overstates cut damage. It is kept below as a stress case.

**Placements** (all in true order):
- `compose_ink`: today's `compose(align=12)` on Stage 1's ink map.
- `compose`: the same, on scan brightness.
- `oracle`: each strip registered to the clean render (template match in its known band, then a robust fit of lengthwise stretch and shift), composited darkest-wins.
- `oracle_ink`: the oracle positions, drawn with the ink map.

Scoring: Tesseract 5.5.3 (`srp+srp_latn+eng`, repo tessdata) against the PDF text. Word recall uses the §3.4 multiset definition. "Within 1 edit" is a secondary search measure: the share of reference words of 4 or more letters found in the output within one edit.

| 29 pages, deployment-like | word recall, median (mean) | CER, median | pages ≥ 0.90 | within 1 edit, median |
|---|---|---|---|---|
| clean render | 0.986 (0.940) | 0.06 | 26/29 | 1.00 |
| `compose_ink` (today) | 0.298 (0.280) | 0.53 | 0/29 | 0.68 |
| `compose` (brightness) | 0.156 (0.151) | 0.56 | 0/29 | 0.42 |
| `oracle` (brightness) | 0.115 (0.112) | 0.91 | 0/29 | 0.27 |
| `oracle_ink` | 0.335 (0.317) | 0.42 | 0/29 | 0.63 |

Training-set stress case (`shred_sr_train_a`, heavier cut damage, 30 complete pages): clean 0.973; `compose_ink` 0.242; `compose` 0.120; `oracle` 0.240; 0/30 pages reach 0.90 under any placement. Within 1 edit, `compose_ink` reaches 0.57.

Other engine: PaddleOCR PP-OCRv5 (Cyrillic and Latin recognisers, local) on 1 training page reads 0.92 clean and 0.10–0.21 on every placement. It was not run on the full set: about 25 minutes per page on CPU. Both engines fail the same way.

What this shows:
1. **Kill.** No placement × engine reaches 0.90 on any page. Under §6 that kills a standard-OCR text layer at 4 mm.
2. **Placement is not the limit.** A perfect placement gains only about +0.04 over today's `compose`. In the images, text lines line up, yet nearly every word has one or two letters broken at a cut (о→с, н→ч, б→6). That is why within-1-edit recall (0.63–0.68) is about double the exact recall.
3. **Stage 1's ink map beats raw brightness as OCR input.** It removes the dark edge shading along each cut, which Tesseract otherwise reads as rules and table borders. Removing long vertical lines afterwards did not recover this (tried on 6 pages; no gain). The ink map, though, deletes coloured print. On training pages with tinted ink, letters came out as outlines (§2.3 should note this).
4. **Strip width decides.** D2's real strips are about 11 mm, and a crude placement reads at about 0.80 there (§3.5, set recall). At 4 mm a 10-point word is almost always cut. Report feasibility as a function of strip width, not as one number.

**Edge-model shift** (`shift_check.py`, 15 pages of `runs/deep/sr_dev_4mm`, 455 true-neighbour pairs; the reference is registration to the clean render, translation only):

| method | mean abs. error | median | within 3 px | off by more than half a line (> 25 px) |
|---|---|---|---|---|
| EdgeNet `shift` via `edge_shift_fn` | 2.4 px | 2 px | 0.80 | 0.00 |
| ink-profile `_shift` (used by `compose(align=12)`) | 15.2 px | 6 px | 0.38 | 0.22 |
| top-aligned (no shift) | 15.9 px | 7 px | 0.29 | 0.22 |

228 pairs were left out (a blank strip or weak registration), so there is no measurement where EdgeNet has least evidence. **Use EdgeNet's shift, not the ink-profile search, for placement**, and put it in `assembly.json`. The ground truth's `y_top` is the position across the page, not along the strip, so it cannot be used for this check without registration.

**Simulated strip geometry the image layer must model** (seen while building the oracle):
- the text inside a strip is tilted against the cut edges (feed skew, ±0.5°);
- strips are stretched lengthwise by up to about 1% (`stretch_sd`), so a single shift leaves steps of up to half a line at the far end.

The transform per strip should therefore be translation plus lengthwise scale (and possibly rotation), recorded per strip, not a shift alone.

**Pivot (started 29 Oct; pilot result in §6.2).** Point 1 of the plan: train a recogniser on simulated cut-damaged Serbian text lines. Judge it by the same 29-page measure, with the placement fixed to `oracle_ink` or EdgeNet's shift. A cheaper interim for investigator search: match search terms within 1 edit against the current OCR.

### 6.2 Pilot recogniser (29 Oct 2026; CRNN numbers superseded by §6.4)

> **Superseded: train/dev leak (found 29 Oct, evening; leak-free numbers in §6.4).** The 29 dev pages come from EdgeNet's held-out documents (sha1 split, `make_kill_set.py`), but `shred_sr_train_a/b/c` were shredded from *all* 510 training PDFs, held-out ones included. All 29 dev pages also appear, shredded differently, in the recogniser's training data, so the CRNN numbers below are optimistic by an unknown amount (the model may have learned these very lines). The Tesseract numbers are unaffected. The leak-free retrain (`train_lines.py --exclude_heldout`) is in §6.4.

**Data** (`model2_readable_page/line_reader/make_lines.py`). From the 867 complete pages of `shred_sr_train_a/b/c`, I placed every strip at its oracle position, as in §6.1. Each strip was then shifted lengthwise by N(0, 2.5 px), standing in for EdgeNet's shift error (median 2 px). I cut each text line out by the source PDF's line box and used the PDF's text as the label. Each line comes in two renderings, Stage 1's ink map and luminance, plus clean copies. I dropped lines whose ink map kept less than 35% of the clean ink (coloured print, which the ink map removes): 4,339 lines. That leaves 85,020 training lines, including 15% clean copies, and 208 characters. Dev: the same 29 kill-test pages (validation documents, none of them in training), about 2,100 lines.

**Model** (`model2_readable_page/line_reader/train_lines.py`). A small CRNN (5 conv blocks, 2-layer BiLSTM, CTC), trained from scratch on lines 32 px high. 4 epochs, batch 64, AdamW with one-cycle learning rate, light augmentation. It took about 1.5 h on the M5 Pro GPU (MPS). Dev line character error per epoch: on ink lines 0.173, 0.117, 0.094, 0.089; on clean lines 0.043, 0.024, 0.019, 0.018. It was still improving.

**Page-level result** (`model2_readable_page/line_reader/eval_lines.py`). Each page's lines are joined in PDF order and scored exactly as in §6.1. Both engines read the same crops (Tesseract `--psm 7`, srp+srp_latn+eng).

| Rendering | Engine | Word recall, median (mean) | CER, median | Pages ≥ 0.90 | Within 1 edit, median |
|---|---|---|---|---|---|
| clean | CRNN | 0.978 (0.954) | 0.007 | 24/29 | 1.000 |
| clean | Tesseract | 0.961 (0.930) | 0.022 | 23/29 | 0.994 |
| ink, exact oracle | CRNN | 0.767 (0.735) | 0.053 | 5/29 | 0.950 |
| ink, exact oracle | Tesseract | 0.270 (0.297) | 0.325 | 0/29 | 0.570 |
| luminance, exact oracle | CRNN | 0.822 (0.768) | 0.048 | 7/29 | 0.962 |
| luminance, exact oracle | Tesseract | 0.252 (0.279) | 0.387 | 0/29 | 0.554 |
| **ink, oracle + 2.5 px jitter** | **CRNN** | **0.742 (0.727)** | **0.057** | **7/29** | **0.951** |
| ink, oracle + 2.5 px jitter | Tesseract | 0.256 (0.276) | 0.349 | 0/29 | 0.570 |

Reading:
- Training on cut damage roughly triples exact word recall over Tesseract on the same lines (0.26 → 0.74). Within-1-edit recall reaches 0.95, which is enough for investigator search.
- The kill criterion (≥ 0.90 on intact pages) is not yet met on most pages, but 7/29 pages pass. Character error is about 6%: most remaining word misses are one wrong letter or a dropped space at a cut. Numbers still slip (e.g. "833.334,33" for "833.333,33"). For a court-facing layer this is the worst kind of error, so digits need their own confidence handling.
- Luminance reads better than the ink map (0.82 against 0.77), because the ink map drops coloured print. Stage 2 should read luminance pixels at Stage 1's positions.
- 2.5 px of placement jitter costs little (0.767 → 0.742), consistent with §6.1: EdgeNet's shift is good enough.

**What this does not yet test (assumed, not checked):**
- Line finding. The line boxes come from the PDF; a deployed system must find lines on the composed page.
- Real placement. Placement here is oracle plus jitter, not EdgeNet's shift chained across a whole page, and not wrong joins.
- Real shreds. All of this is simulated 4 mm strips; D2 (real, about 11 mm, English) is the obvious next check.
- One seed, one small model and 4 epochs. Still improving at the end, so this is a floor for this setup, not a ceiling.
- About 1% of labels carry PDF extraction artefacts (the "ti" ligature stored as Ɵ, private-use bullet glyphs), in both training and scoring.

Correction: the evaluation loader at first cut lines at the training width limit (1,100 px at 32 px high). Rescored at full width, the numbers above barely move (e.g. ink + jitter 0.742 → 0.742, clean pages ≥ 0.90 24 → 26/29). In training the same cut affected 1.4% of lines (image cut, label not), a little label noise.

### 6.3 End to end (29 Oct 2026; CRNN numbers superseded by §6.4)

`model2_readable_page/core/e2e.py` runs the same 29 dev pages, in the true order (Stage 1's ordering is assumed right; wrong joins are not tested), with nothing taken from the clean render or the PDF:
- **Placement:** EdgeNet's lengthwise shift per join (`deep.compat` with `edgenet_s0.pt` on `runs/stage2/kill_dev` → `runs/stage2/kill_dev_compat.npz`, then `textsearch.compose` with `edge_shift_fn`). One shift per join, no stretch correction, strips cropped to their median cut edges.
- **Line finding:** either Tesseract's layout analysis (`--psm 3` line boxes) or a simple morphological finder (`find_lines`: dark pixels minus long vertical structures, smeared sideways, tall components split at profile minima).
- **Reading:** the §6.2 CRNN, and Tesseract `--psm 7` on the same crops; Tesseract on the whole page for reference.

| Rendering | Lines from | Reader | Word recall, median (mean) | Pages ≥ 0.90 | Within 1 edit, median |
|---|---|---|---|---|---|
| clean | PDF boxes (§6.2) | CRNN | 0.978 (0.956) | 26/29 | 1.000 |
| clean | morphological | CRNN | 0.899 (0.880) | 14/29 | 0.979 |
| clean | Tesseract layout | CRNN | 0.939 (0.867) | 17/29 | 0.990 |
| clean | whole page | Tesseract | 0.986 (0.940) | 26/29 | 1.000 |
| **luminance, EdgeNet** | **morphological** | **CRNN** | **0.578 (0.551)** | **1/29** | **0.870** |
| luminance, EdgeNet | morphological | Tesseract | 0.236 (0.235) | 0/29 | 0.608 |
| luminance, EdgeNet | Tesseract layout | CRNN | 0.007 | 0/29 | 0.013 |
| luminance, EdgeNet | whole page | Tesseract | 0.192 (0.175) | 0/29 | 0.524 |
| ink, EdgeNet | morphological | CRNN | 0.554 (0.493) | 0/29 | 0.860 |
| ink, EdgeNet | whole page | Tesseract | 0.335 (0.310) | 0/29 | 0.710 |

(Character error is not comparable across rows here: found lines come in a different reading order from the reference text, especially in tables, so only the bag-of-words measures are used.)

Reading:
- End to end, the trained recogniser beats every Tesseract setting by a wide margin: 0.58 against at best 0.34 exact, and 0.87 against 0.71 within 1 edit. It does not pass the kill bar (1/29 pages at 0.90).
- **Line finding** costs about 0.08 on clean pages (0.98 → 0.90 with the morphological finder). Tesseract's layout analysis finds nothing usable on composed luminance pages (it reads the cut edges as graphics), so the line finder must be our own.
- **Composition mismatch** is the larger loss (about 0.15–0.20). The model was trained on oracle composites (overlapping strips, darkest pixel wins, stretch corrected). `compose` butts cropped strips together with one shift per join and leaves the light frayed edge of every strip as a faint vertical line. The page is easy for a person to read; the model has not seen this rendering.

**Next steps, in order of value:** (1) train on lines cut from `compose` + EdgeNet renderings of the training sets (labels by mapping PDF line boxes through the known strip positions), luminance; (2) train the line finder's output distribution in (or train a small line detector on simulated pages); (3) train longer on more pages; (4) per-word confidence with digits flagged; (5) D2 as a real-shred check; (6) wrong joins: score with Stage 1's own order rather than the true one.

### 6.4 Leak-free text model, page image and Stage 1 → Stage 2 (checked, 29–30 Oct 2026)

**Leak.** `kill_dev` pages come from EdgeNet's held-out documents (sha1 split, `make_kill_set.py`), but `shred_sr_train_a/b/c` were shredded from all 510 training PDFs, so every dev page was also in the §6.2/§6.3 training data. All new training excludes the held-out documents (`--exclude_heldout` in `train_lines.py` and `make_fill_data.py`).

**Text model, leak-free** (`runs/stage2/rec_noleak`). From scratch on 143,578 lines: the §6.2 oracle lines plus lines cut from `compose`-style pages (`make_compose_lines.py`: strips butted and shifted as Stage 1 places them, true shift + N(0, 2.5 px), labels by composing a line-id map exactly like the strips), held-out documents removed. 4 epochs, about 1.7 h on MPS. Dev line CER on ink lines 0.098 (leaked pilot 0.089).

| 29 dev pages | Word recall, median (mean) | Pages ≥ 0.90 | Within 1 edit, median |
|---|---|---|---|
| PDF line boxes, ink, oracle + 2.5 px jitter | 0.764 (0.721) | 4/29 | 0.957 |
| End to end: EdgeNet shifts, lines found (`find_lines`), luminance | **0.662 (0.610)** | 1/29 | **0.928** |
| Same, ink map | 0.642 (0.569) | 1/29 | 0.905 |
| Tesseract whole page, best rendering | 0.335 (0.310) | 0/29 | 0.710 |
| Clean page, lines found, CRNN (line-finding ceiling) | 0.897 (0.885) | 12/29 | 0.981 |

The leak inflated little; training on compose-style lines added about 0.08 end to end (0.578 → 0.662). The kill bar (0.90) is still not met; within-1-edit recall (0.93) is enough for investigator search.

**Page image** (the human-readable output; `a4_compose.py`, `fill_*.py`):
- *A4 frame.* Strips at their true pitch on the nearest standard page size (A4 or US Letter, from strip count × width and strip length), paper lost at the cuts kept as thin grey gaps; per-strip lengthwise stretch and shift fitted to the neighbours' ink profiles, starting from EdgeNet's shifts; frayed edge lines lightened. Against registration truth on 4 pages (288 neighbour checks), neighbour misalignment falls from a median 3.2 px (EdgeNet shifts alone) to 1.3 px; within 3 px from 47% to 80%.
- *Gap filler.* A U-Net (1.9 M parameters; input: page, paper cover, editable zone = gaps ± 5 px) predicts the page; only the zone is taken from it, all other pixels stay the scan; ink it adds is drawn in red. Training pairs: strips at registered positions vs the PDF render, the render warped onto the strips by smoothed dense optical flow (`fill_align.py`; without it the targets sit 1–10+ px off and the net learns to blur), pages whose strips do not match the render dropped, re-laid-out pages dropped. 553 pages from sets a/b/c. Zone L1 on dev: 0.036 against 0.063 for leaving gaps blank (43% lower).
- *Real shreds (D2, 20 pages, English, Leadership 7348 shredder).* Tesseract set recall of ≥3-letter ISRI words: today's `compose` 0.663, A4 frame 0.638 (the honest gaps break words), A4 + filler 0.673. The filler is trained on simulation only; real cut damage (less paper lost, misaligned halves) differs and the gain is small. Real paper stretch fitted at about 1.000 (simulator: sd 0.004).

**Stage 1 → Stage 2 back to back.** `global_solve` on `kill_dev` with pages known (single-page TSP, MCMC confidence): 73% of joins right, 87% between two inked strips (most errors are blank-to-blank, invisible on the page). `a4_compose.py --solution` takes the chains as the only order. Fully mixed solving (`--mixed`) splits the 40 pages into 1,254 chains (join precision 0.988, cautious); Stage 2 needs whole pages, so chain-to-page assembly is the open link.

**Word correction (lexicon, local LM, Jev; 30 Oct).** On the same end-to-end readings (29 dev pages, luminance, lines found):

| | Word recall, median (mean) | Within 1 edit |
|---|---|---|
| CRNN alone | 0.662 (0.610) | 0.928 |
| Nearest word in SrbAI's lexicon (`Serbian-AI-Society/SrbAI`, MIT; 264k forms per script) + training-text counts (`lexicon_fix.py`) | 0.745 (0.713) | 0.925 |
| Candidates scored by image (CTC) + Serbian GPT-2 (`jerteh/gpt2-orao`, on Latin transliteration; `lm_fix.py`) | 0.770 (0.732) | 0.952 |
| + Jev (jev-latest) choosing among the top 4 where the local margin < 3 nats (`jev_fix.py`) | 0.773 (0.736) | 0.952 |

Numbers are never changed. The LM weight (1.0) was not tuned beyond a 4-value sweep on these pages (0.3–1.0 all within 0.011). Jev (hosted; the user approved sending these simulated public-document lines, 769 questions in 575 requests, 330k input tokens) changes little at page level because few words reach it, but word by word it is the better judge: of the 767 ambiguous words, 48% have the true word among the candidates; on those, Jev picks it 71% of the time against 61% for the local scorer, and 92% (against 61%) when its probability is ≥ 0.8 (62 words). So the next limit is candidate generation (52% of ambiguous words have no right candidate: more than 2–3 damaged letters, or a cut that split or merged words), not the judge. Any corrected word is inferred, and must stay marked as such in a court-facing text layer.

**30 Oct, deeper round (frozen test set, real damage, word candidates).**
- *Frozen test set.* `make_frozen_test.py` shredded the 59 untouched test PDFs once (`runs/stage2/frozen_test`, SHA-256 of the ground truth in `frozen.json`), before any of the work below; it is evaluated once, at the end.
- *Split and merged words.* `lm_fix.py --splitmerge` adds candidates where a cut lost a space (one read word = two real words) or invented one (two read words = one real word). Same 29 dev pages, image + gpt2-orao (lam 1): word recall median 0.770 → **0.802** (mean 0.732 → 0.756), pages ≥ 0.90 1 → 3 of 29, within 1 edit 0.952 → 0.957. (Tuned on these pages; the frozen test will say whether it holds.)
- *The filler on real cuts.* `d2_pairs.py` registers each original ISRI scan onto Stage 2's page of D2's real shredded strips (affine ECC, then smoothed optical flow); 19 of 20 pages align (ink agreement 0.82–0.997; D016 dropped). The filler trained on simulation alone does little on real cuts. A 5-fold cross-validation (`fill_cv_d2.sh`; each fold fine-tuned from v2 on simulated pages + the other folds' real pages, half the patches real, 1,500 steps; tested on its own unseen real pages; 95% CIs by bootstrap over the 19 pages):

| Filler on real D2 pages | Red ink that is real ink | Lost ink restored | Zone L1 (blank: 0.047) |
|---|---|---|---|
| simulation only (v2) | 0.764 (0.713–0.824) | 0.165 (0.136–0.209) | 0.042 |
| + real pages of the other folds | **0.830 (0.774–0.897)** | **0.668 (0.612–0.760)** | **0.034** |

  About 15 real page pairs close most of the sim-to-real gap for the filler. Real Serbian shreds (ITBlokada volunteers) would do the same for Serbian pages and fonts; D2 is English, ~7 mm strips.
- *Readability on real shreds, independent reader.* Each D2 page filled by the fold model that never trained on it (`d2_cv_fill.py`), read by Tesseract (eng), scored against the ISRI text (`eval_d2.py`), paired over the 19 pages: word recall +3.8 points over today's `compose` (95% CI +1.9 to +5.6; better on 14/19 pages) and +6.9 over the A4 page without filler (+4.3 to +9.7; 16/19). The simulation-only filler gave no significant gain on the same pages. Final filler: `runs/stage2/fill_v3` (all 19 real pages + simulation); on simulated dev pages it holds at red-ink precision 0.904 and lost-ink recall 0.777 (v2: 0.923, 0.770).
- *Page grouping.* Phase 1's own `global_solve.solve_pages` (text-line signatures; `phase1_pages.py`) beats my `assemble_pages.py` end to end on the dev pile (filler v3, no word correction): pile word recall 0.550 vs 0.521, document recall 0.523 (95% CI 0.388–0.656) vs 0.472 (0.331–0.611); it is now the default in `run_pipeline.py`.
- *Whole system, dev pile* (40 pages, fully mixed, Stage 1's own order, filler v3, lexicon + gpt2-orao + split/merge; `run_pipeline.py`): pile word recall 0.712, document recall 0.676 (95% CI 0.547–0.799; 17 documents). Dev numbers, tuned here; the frozen test decides.

**Not tested:** real Serbian shreds; wrong page grouping; blind human readers; the filler's faithfulness beyond the dev zone error (red strokes sometimes join wrong strokes, e.g. «поиоодког» for «природног»).

### 6.5 Final evaluation, frozen test set (checked, 30 Oct 2026; run once)

Settings were fixed before the run (`model2_readable_page/pipeline_eval/run_final.sh`): Phase 1 order and page grouping (`solve_pages`), filler `fill_v3`, text model `rec_v3`, lexicon + gpt2-orao + split/merge. Data: the frozen test pile (25 test documents, 59 pages, 4 mm strips, fully mixed; no document seen by any Stage 1 or Stage 2 training). Phase 1 returned 88 page images: some pages split, a few merged. "Word recall" = share of the document's words (≥ 2 letters, multiset) that appear in the text read off that document's page images; precision = share of read words that are in the document. Document CIs: bootstrap over the 25 documents. Results in `runs/stage2/final/`.

| Frozen test, 25 documents | Pile recall | Pile precision | Document recall (95% CI) | Median |
|---|---|---|---|---|
| Today: Phase 1's butt-joined page, Tesseract (`srp+srp_latn`) | 0.264 | 0.249 | 0.224 (0.194–0.252) | 0.229 |
| **Full system** | **0.777** | **0.729** | **0.706 (0.620–0.777)** | **0.762** |
| − word correction | 0.656 | 0.617 | 0.598 (0.514–0.672) | 0.687 |
| − filler | 0.762 | 0.714 | 0.693 (0.606–0.763) | 0.782 |
| Same Stage 2 on the true order (59 pages) | 0.797 | 0.741 | 0.773 (0.719–0.821) | 0.826 |

Paired differences over the 25 documents (bootstrap 95% CI; documents better / worse; per-document values and exact intervals in `results/final/paired_differences.csv` and `paired_differences_summary.json`):
- full vs today: **+0.49** (+0.41 to +0.57; 24 / 1)
- word correction: **+0.10** (+0.09 to +0.12; 25 / 0)
- filler, measured by machine reading: +0.011 (−0.001 to +0.025; 15 / 8), *not significant*. Its value is for the human reader (§6.4: real-D2 red-ink precision 0.83), which this measure does not see.
- true order instead of Phase 1's: +0.068 (+0.012 to +0.134). That is the cost of ordering and grouping errors, mostly words attributed to the wrong document when Phase 1 merges pages.

The frozen result (0.706) is a little above the dev pile (0.676), so the tuning on dev did not overfit noticeably.

**10k pile, both phases.** The same 25 test documents shredded as a larger pile (`data/sr_pile10k`: 10,648 strips, flips possible), Phase 1's full solution with orientation repair (`--orient`), the same Stage 2, run once. 327 page images; pile word recall **0.800**, precision 0.754, document recall **0.777 (95% CI 0.736–0.810)**, median 0.807. Same documents as the frozen test, different pages and cuts, so it is not independent of it. Its Stage 1 solution is the stored `runs/scale/sr_pile10k_solution.json`, made with the earlier simulator and the earlier pile solver (71.9% of all joins found), not the current large-pile Model 1.

**Where the misses come from** (`error_breakdown.py`, frozen pile; 17,170 words, 3,829 = 22% missed by the full system):
- *Reading, not ordering.* With the true order recall rises only 2 points at pile level (0.777 → 0.797). About 9 in 10 of the missed words are missed even with perfect order.
- *By kind of word* (share of text; recall full / true order / today):

| | Share | Full | True order | Today |
|---|---|---|---|---|
| Latin script | 22% | **0.68** | 0.72 | 0.20 |
| Numbers | 7% | 0.74 | 0.76 | 0.54 |
| Short, 2–3 letters | 14% | 0.82 | 0.82 | 0.53 |
| Medium, 4–7 | 33% | 0.81 | 0.82 | 0.25 |
| Long, 8+ | 25% | 0.82 | 0.83 | 0.12 |

  Latin-script words are the weakest group (30% of reading misses): the training text is mostly Cyrillic, and gpt2-orao and the lexicon help Latin less. Numbers get no help from correction by design (never changed).
- 71% of the reading misses are ordinary dictionary words. So better reading of the image (more and more varied training lines, a larger model) is the next lever, not a better dictionary.
- *False text.* 27 of every 100 words shown are not in the document (today: 75). 56% of those are real dictionary words (today: 22%), e.g. short forms «по», «но», «ти». This is the risk of correction: a wrong word that looks right. The recognised text is an index for search. The page image, with inferred ink in red, is the record.

**Blind-reading pack** (`make_blind_pack.py`, `runs/stage2/final/blind_pack/`): 12 page images drawn at random (seed 11) from the full system's whole-page outputs on the frozen test (≥ 20 strips; 57 such pages). Includes an instruction sheet in Serbian (transcribe what you can read, `?` for unreadable, do not guess from context, note time per page). The key with page ids and reference text is a separate file not to give to readers. Two of the 12 are mixed groups (Phase 1 merged strips from several pages), as they would be in practice. Not yet run with people.

**Checked vs assumed.**
- *Checked:* every number above, on simulated 4 mm Serbian shreds of held-out documents, scored automatically; the filler on 19 real English shredded pages (D2).
- *Assumed, not checked:*
  - that machine word recall tracks what a person can read (the blind pack is how to check this);
  - that real Serbian shreds behave like the simulator after the D2 adaptation;
  - that the red ink is never mistaken for evidence (it is a display convention, not enforced in the file; `run_pipeline.py` now also writes `_a4.png` without filler pixels and `_zone.png`, the mask of every pixel the filler wrote, and §2.1's original-pixel PDF is not implemented).

## 7. Risks

- **Fabrication.** A VLM or LM fills a gap or a doubtful seam with fluent, wrong text. Mitigation: architecture rules (the court version has no LM text), the fabrication measure in §5.3, and visible labelling.
- **False security from a clean-looking page.** A smooth composite hides a wrong join. Mitigation: the join layer is on by default in both versions, and doubtful words carry low confidence.
- **Correlated errors.** Text was already used to *choose* joins in Stage 1 (Vrabac/Qwen re-reading). Reading the result with a similar model and treating agreement as confirmation is double counting. Keep the Stage 1 text evidence and the Stage 2 reading confidence apart in reporting.
- **Simulator dependence.** Cut erosion, stamps and lighting all come from `shredder.py`. All Serbian evaluation is simulated (as in the paper). The OCR cost could be over- or understated on real shreds.
- **Lossy compression.** JBIG2 or aggressive JPEG in the output PDF can change glyphs. Use lossless only for the image layer.
- **Look-alike letters across scripts.** Search over the text layer should index both a Latin and a Cyrillic form, or one transliterated form, while showing the script that was printed.
- **Tool versions.** Tesseract 4.1.1 in the probe VM vs probably 5.x on the Mac. Pin engine versions in the processing log.

---

## 8. Open questions for the author

1. Which jurisdiction and audience is the court version for (Serbian criminal or administrative procedure)? Do you have contacts for what a court expert would need to see?
2. May a local VLM (Qwen3-VL via mlx-vlm, about 8–32B) be downloaded for the investigator layer? Some weights exceed 2 GB, which needs your OK under the handoff rules. No hosted API has been or will be used without your OK.
3. ~~D2 matching~~ Done (§3.5). Remaining question: is D2 Stage 2 development or held-out test?
4. ~~Roles of `sr_pile10k` and `practice_stack`~~ Answered by the Stage 1 session (§5.1).
5. Should Stage 1 emit the proposed `assembly.json` (per-join shift and alternatives, gap estimates, settings)? It touches existing code, so I left it.
6. Is a fine-tuned recogniser for cut-eroded Serbian lines in scope? (It is the likely fix if the kill test fails.)
7. PDF/A-3 with embedded ALTO/JSON, or a PDF plus sidecar files?

---

## 9. Prior work (from a delegated literature scan; URLs not all opened by me)

**Established** (peer-reviewed, official documentation, or widely reported):
- **Tesseract** `srp`/`srp_latn` LSTM models, best vs fast; Apache-2.0. https://tesseract-ocr.github.io/tessdoc/Data-Files-in-different-versions.html · https://github.com/tesseract-ocr/tessdata_best
- **PaddleOCR PP-OCRv5** lists Serbian Cyrillic and Serbian Latin models (accuracy is vendor-reported). https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html
- **Kraken / eScriptorium**: trainable, outputs ALTO/PageXML/hOCR. https://kraken.re/main/
- **Serbian OCR with BERT post-correction** (LexBERT, *Applied Sciences* 2025): confidence-gated, edit-distance-limited correction. https://www.mdpi.com/2076-3417/15/2/615 · SCyDia (EURALEX 2022): https://ids-pub.bsz-bw.de/files/11195/Ilic_SCyDia_2022.pdf
- **ICDAR 2017 and 2019 post-OCR competitions**: detection and correction tasks; modest correction gains. https://sites.google.com/view/icdar2017-postcorrectionocr · https://zenodo.org/records/3459116
- **LLM post-correction gains on English historical text** (LT4HALA 2024). https://aclanthology.org/2024.lt4hala-1.14
- **KIE-HVQA (NeurIPS 2025)**: an OCR-hallucination benchmark on degraded documents; strong VLMs score about 35 on unclear characters. https://arxiv.org/html/2506.20168v2
- **Xerox JBIG2 digit substitution (2013).** https://www.theregister.com/2013/08/06/xerox_copier_flaw_means_dodgy_numbers_and_dangerous_designs/
- **SWGDE Image Processing Guidelines 15-M-002**: work on copies; controlled, repeatable, documented. https://www.swgde.org/documents/published-complete-listing/15-m-002-swgde-image-processing-guidelines/
- **ENFSI BPM-DI-01**: enhance only a copy, validate tools, log parameters. https://www.mvr.bg/upload/19089/enfsi-bpm-di-01.pdf
- **ISO/IEC 27037** (preservation of digital evidence; analysis is in 27042). https://www.iso27001security.com/html/27037
- ***State v. Puloka*** (King County, WA, 2024): AI-enhanced video excluded under Frye. A trial-court ruling, not binding. https://www.americanbar.org/groups/litigation/resources/litigation-news/2024/fall/court-excludes-aienhanced-videos-trial-evidence/
- **ALTO** `WC`/`CC` confidences: https://loc.gov/standards/alto/techcenter/layout.html · **hOCR** `x_wconf`: https://kba.github.io/hocr-spec/ · **OCRmyPDF** (PDF/A, invisible text): https://ocrmypdf.readthedocs.io
- **Paixão et al.** on character shapes and metric learning for strip reconstruction (no transcription). https://openaccess.thecvf.com/content_CVPR_2020/papers/Paixao_Faster_Reconstruction_of_Shredded_Text_Documents_via_Self-Supervised_Deep_Asymmetric_CVPR_2020_paper.pdf

**Preliminary or speculative** (preprints, vendor claims, single studies):
- **"No Free Lunches"** (2025): open LLMs made Finnish OCR *worse* (−19 to −77%). https://arxiv.org/html/2502.01205v1
- **ICDAR 2026 HIPE-OCRepair**: over-correction of clean text is a recurring problem. https://arxiv.org/pdf/2607.08143
- **"Reading or Guessing?"** (2026): VLMs degrade far more than classic OCR under character perturbation; failures include script switching and repetition. https://arxiv.org/pdf/2605.27750
- **TextHalu-Bench**: models output the expected word instead of the letters shown. https://arxiv.org/pdf/2506.05551
- **VLM OCR models and local running:**
  - Qwen3-VL: https://arxiv.org/pdf/2511.21631
  - PaddleOCR-VL: https://arxiv.org/pdf/2510.14528
  - DeepSeek-OCR: https://arxiv.org/abs/2510.18234
  - dots.ocr: https://github.com/rednote-hilab/dots.ocr
  - olmOCR (English-only): https://arxiv.org/html/2502.18443v2
  - Apple-silicon runner mlx-vlm: https://github.com/Blaizzy/mlx-vlm
  - No Serbian evaluations found for any of them.
- **Surya** reports Serbian at 94.1% (own benchmark; weights under a restrictive licence). https://github.com/datalab-to/surya
- **Gap:** no published evaluation of OCR on reassembled strip-shredded pages was found. The measurement in §5 would be new.
