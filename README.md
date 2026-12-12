# strip-reconstruct

Reassembling documents cut by a strip-cut shredder, with a calibrated
confidence for every join. Built for Serbian official documents (Cyrillic and
Latin), evaluated on public benchmarks of real shredded English and Portuguese
documents.

- An edge model trained **only on simulated Serbian shreds**, with a different
  simulated shredder for every training page, is on par with the published state
  of the art on real shreds: single-page accuracy 97.7% (S-MARQUES) and 98.5%
  (S-ISRI-OCR), against 96.8% and 95.4% published. Compared page by page with the
  published model re-run under our protocol, the difference is within noise.
- **Blind test on new documents:** 895 pages from 500 Serbian government documents
  collected after the system was frozen, shredded in simulation under nine shredder
  settings into 36 heaps of 10,600–14,400 strips. 94.0% of the joins made are
  correct (95% interval 93.4–94.5) and 90.9% of the true joins are found; per setting,
  precision ranges from 79.7% (every shredder parameter doubled) to 98.1%. Joins
  between two inked edges are 98.4% correct, with calibrated probabilities; joins
  with a blank edge (26% of all) are 81.0% correct and over-confident
  (see [Blind test](#blind-test-on-new-documents)).
- Every join gets a probability. With the previous edge model, calibration error on the
  real benchmarks was 1.5–1.8% (single pages; not yet re-measured for the current one).
  In large piles the join score is a review rank: after calibration it is right on average
  over a single-feed pile, but over-confident on the least confident joins
  (`model1_reassembly/docs/pile_join_calibration.md`).
  For 99.9% join precision, a person checks 26–41% of joins, least confident first
  (36–41% on the real benchmarks, 26% on simulated Serbian shreds).
- Whole piles of 10,000–14,000 strips are solved with one command, whether the
  pages went into the shredder normally, sideways or both (see [Large piles](#large-piles)).
- A second stage turns the reassembled strips into a page a person can read: strips
  aligned on an A4 frame, ink lost at the cuts drawn back in red, and a searchable
  text layer. On 25 unseen documents it reads 71% of the words (95% CI 62–78%),
  against 22% for standard OCR (see [Readable page](#readable-page-model-2)).
- All Serbian shreds are simulated. Harsh shredders, blank margin strips and heaps
  that mix very long strips with normal ones are the weak points; torn or folded
  strips are largely unsolved. See the paper's limitations.

Paper: `paper/full/en_main.tex` and `en_appendix.tex` (English, revised 12 December 2026),
`paper/full/sr_main.tex` and `sr_dodatak.tex` (Serbian, not yet revised), built by
`paper/full/build.sh` into `en_main.pdf`, `en_appendix.pdf`, `sr_main.pdf` and
`sr_dodatak.pdf`. Journal version of the Model 1 paper: `paper/journal/`; Model 2
paper: `paper/model2/`. Story page (Serbian): `demo3/`.

## What it does

![From shuffled strips to a readable page](docs/img/pipeline.jpg)

One page of a Serbian law from the test set, which no model was trained on. It was cut into
37 strips of 4 mm. **Input:** the scanned strips, shuffled; in practice they are mixed with
the strips of every other page in the bag. **Model 1** finds which strips belong to the page,
puts them in order and aligns them. Text is already legible in places but cut at every
seam: standard OCR reads 24% of this page's words. **Model 2** places the strips on an A4
page and draws back the ink lost at each cut, always in red, so a guess is never mistaken
for the scan. Our reader gets 89% of the words on this page; the average over the test set
is 71%.

![The same lines, enlarged](docs/img/pipeline_zoom.jpg)

## Two models

| | Model 1: reassembly | Model 2: readable page |
|---|---|---|
| Does | puts strips into pages and orders them, with a probability per join | turns ordered strips into a page a person can read, plus searchable text |
| Folder | [`model1_reassembly/`](model1_reassembly/README.md) | [`model2_readable_page/`](model2_readable_page/README.md) |
| Library | `src/strip/` | scripts in the model folder (imports `src/strip/`) |
| Weights | `models/deep/`, `models/feed_net.pt`, `models/scale/` | `models/stage2/` |
| Docs | `TRAINING.md`, `DATA.md`, `MODEL_CARD.md` in each model folder | same |

Model 1's output is Model 2's input. Each model folder has a 5-minute quickstart.
Every headline number, with the file it comes from: [`docs/RESULTS.md`](docs/RESULTS.md).
Use of AI tools, and how results were checked: [`AI_USE.md`](AI_USE.md).

## How it works

```
PDF pages ─► simulated shredder and scanner (src/strip/shredder.py)
          ─► EdgeNet: per-edge embeddings, self-supervised (src/strip/deep/)
          ─► calibrated join log-odds (src/strip/deep/compat.py, calibrate.py)
          ─► page grouping by text-line fingerprints (src/strip/global_solve.py)
          ─► order: asymmetric / generalised TSP with LKH (src/strip/global_solve.py)
          ─► per-join posteriors (MCMC) and a review queue
          ─► Stage 2, readable page (model2_readable_page/pipeline_eval/run_pipeline.py):
             A4 frame and per-strip alignment ─► gap filler (U-Net, added ink in red)
             ─► line reader (CRNN) ─► word correction (SrbAI lexicon + gpt2-orao)
```

## Training data: simulated shreds

No Serbian document has been through a real shredder for this project yet, so every model
trains on shreds the simulator makes from public PDF pages (`src/strip/shredder.py`). It cuts a
rendered page into strips about 4 mm wide, frays and tears the cut edges, loses a little ink
along each cut, skews and bends the strips, and scans them on a blue backing with realistic
lighting, blur, noise and JPEG compression. Its cut-edge settings were calibrated against
real shredded paper from the public benchmarks (`model1_reassembly/single_page/calibrate_shredder.py`).

![How a page is cut](docs/img/sim_cutting.jpg)

A page can go into the shredder normally, with the cuts across the text lines, or sideways,
with the cuts running along them, which is much harder. Both are simulated, and so are piles
that mix the two.

![Cut directions and a stain](docs/img/sim_variants_a.jpg)

![Stamps, wrinkles, tears](docs/img/sim_variants_b.jpg)

Each panel is the same page, its strips in true order as they come off the scanner, before
any alignment. The damage options (`--damage realistic`, or one by one) include:
- stains, stamps and signatures;
- wrinkles and creases;
- torn and folded strips;
- missing strips, duplex pages and show-through;
- phone photos instead of scans;
- mixed strip widths and junk paper.

What each option does, and how strong it is: `model1_reassembly/docs/damage_model.md`. The
figures are made by `model1_reassembly/demos/readme_figures.py`.

## Large piles

`model1_reassembly/large_piles/solve_pile.py <pile> <out_dir>` takes a heap of strips and:

1. detects for each strip whether its page was fed normally or sideways
   (`src/strip/feed_net.py`, a small CNN reading letter orientation), and splits a
   mixed pile in two;
2. shortlists 48 candidates per strip instead of scoring all pairs (`src/strip/scale.py`);
3. re-scores the shortlist on the full-resolution cut contour and each edge's roughness
   (`model1_reassembly/large_piles/pile_contour.py`, `model1_reassembly/large_piles/pile_rerank.py`), which tells a cut
   from a straight page edge;
4. groups strips into pages and orders them (`model1_reassembly/large_piles/run_pile.py`).

The current pipeline is `models/scale/pipeline_r2.json` (edge model `models/deep/edgenet_r2_s0.pt`
and the pile-stage models refitted for it; frozen in `model1_reassembly/docs/robustness_frozen.md`).

### Blind test on new documents

500 Serbian government documents (250 Cyrillic, 250 Latin; 895 pages) were collected after
the pipeline was frozen and never used for any choice. They were shredded in simulation
under nine settings: the tuned simulator, its parameters all halved (`low`) and all doubled
(`high`), and six random shredder profiles, which are those of the development piles, so
the test is blind to the documents, not to the shredders. Each setting gives four heaps
of 10,600–14,400 strips, half of them upside down, blank strips kept. Design:
`model1_reassembly/docs/fresh_docs_test.md`; results: `model1_reassembly/docs/fresh_docs_results.md`.

| | Joins right | Joins found |
|---|---|---|
| All 36 heaps (95% interval, heaps and documents resampled) | 94.0% (93.4–94.5) | 90.9% (90.1–91.6) |
| Per setting | 79.7% (`high`) to 98.1% | |
| Mean of the six random profiles | 95.4% (92.8–97.2) | |
| Joins between two inked edges | 98.4% | |
| Joins with a blank edge (26% of joins) | 81.0% | |

A person checking a heap's least confident joins first reaches 99% join precision after a
median of 3.9% of them (0.9–17% across six of the nine settings). Heap 1 of every setting holds
one 1.2 × 1.1 m sheet cut into about 300 very long strips; that heap is the weakest, and
diagnostic runs after the test show the loss comes from the sheet, not from heap size.

### Earlier test piles (previous edge model)

Results on the held-out test piles (193 pages each, edge-calibrated simulator), with the
previous edge model (v1) and pile stage.
The reported runs used settings frozen on separate dev piles and committed before the
run; every test evaluation, including earlier ones, is in
`model1_reassembly/docs/test_evaluations.md`. The 95% intervals come from resampling whole pages
(`model1_reassembly/large_piles/pile_ci.py`).

| Pile | Strips | Joins found | Joins right | To review for 99.9% precision |
|---|---|---|---|---|
| Normal feed | 10,664 | 96.1% (95.6–96.6) | 98.5% (98.2–98.7) | 4.2% (3.4–5.4) |
| Sideways | 13,823 | 92.6% (92.1–93.1) | 98.3% (98.1–98.6) | 11.5% (10.3–13.6) |
| Mixed feeds | 12,274 | 90.8% (89.9–91.5) | 96.6% (96.1–97.0) | 13.4% (11.0–15.6) |

The intervals cover the choice of pages only. All strips are simulated; whether real
cuts tear like the simulator is the largest open question. Details:
`model1_reassembly/docs/normal_pile_v2_frozen.md`, `model1_reassembly/docs/sideways_pile_frozen.md`,
`model1_reassembly/docs/sideways_results.md`, `model1_reassembly/docs/mixed_pile_results.md`.

## Readable page (Model 2)

Stage 1 gives the order of the strips; Stage 2 turns that into a page a person can
read. The strips are placed at their true spacing on an A4 or Letter frame and
aligned to their neighbours. A small U-Net draws back the ink lost at each cut,
**always in red**: red ink is the model's guess, not the scan. A line reader trained
on cut-damaged Serbian lines and a word corrector (SrbAI lexicon, local Serbian
GPT-2) make a searchable text layer. Numbers are never corrected.

Run once on a frozen test pile (25 unseen documents, 59 pages, 4 mm strips, fully
mixed), Stage 1's own order and page grouping, word recall per document with 95%
intervals over documents:

| | Words read correctly |
|---|---|
| Today: Stage 1's page, standard OCR (Tesseract) | 22% (19–25) |
| **Stage 1 → Stage 2** | **71% (62–78)** |
| without word correction | 60% (51–67) |
| with the true strip order | 77% (72–82) |
| 10k-strip pile, same documents, older Stage 1 solution* | 78% (74–81) |

\* The 10k pile's Stage 1 solution comes from the earlier simulator and the earlier pile solver
(71.9% of all joins found), not from the current large-pile Model 1.

On 19 real shredded English pages (D2), 83% of the red ink matches real ink. 27% of
the words in the text layer are wrong, half of them real words, so the text is a
search index and the page image is the record. Not yet checked: real Serbian shreds
and reading by people (a blind-reading pack is in `model2_readable_page/reports/make_blind_pack.py`).

```bash
uv run --with rapidfuzz --with pymupdf --with scikit-learn python model2_readable_page/pipeline_eval/run_pipeline.py \
    --set <shredded set> --strip-mm <shredder's strip width> --filler models/stage2/fill_v3.pt --reader models/stage2/rec_v3.pt --out <out dir>
```

Details, ablations and error analysis: `model2_readable_page/docs/readable_pdf_investigation.md` (§6.4–6.5).

## Repository

| Path | What |
|---|---|
| `src/strip/` | Model 1 library: contract, simulator, features, EdgeNet, calibration, solvers, evaluation |
| `model1_reassembly/` | Model 1 projects: `single_page/` (benchmarks), `solver_studies/`, `sideways_feed/`, `large_piles/`, `physical_tests/`, `paper_tools/`, `demos/`, `archive/` (one-off checks), `docs/` |
| `model2_readable_page/` | Model 2 projects: `core/`, `page_frame/`, `gap_filler/`, `line_reader/`, `word_correction/`, `pipeline_eval/`, `reports/`, `archive/`, `docs/` |
| `models/` | all trained weights (77 MB in total); `models/SHA256SUMS` lists their hashes, checked before every load (see "Verifying weights" in `CONTRIBUTING.md`) |
| `tools/` | `fetch_data.py` (download the data release), `weights_sums.py` (check or rewrite `models/SHA256SUMS`), `run_pool.py` and `run_queue.sh` (run heavy jobs under a memory cap), `watch_fresh.py` and `watch_controls.py` (terminal dashboards for the blind test) |
| `docs/` | shared: `RESULTS.md`, `evaluation_protocol.md` (roles of every dataset), `literature.md` |
| `data/`, `data_sources/` | Serbian source PDFs; `data_sources/sr_gov_sources.csv` lists each page's URL, checksum and terms |
| `paper/` | short and full paper; `paper/full/numbers.tex` holds every number with its source file |
| `paper/journal/` | Model 1 paper, journal version (`paper.tex`, `appendix.tex`, built PDFs); `build.sh` builds it, `tools/journal_data.py` writes `generated/` |
| `paper/model2/` | Model 2 paper (`main.tex`, `appendix.tex`, built PDFs, same IEEE format as the Model 1 paper); `build.sh` regenerates `numbers2_auto.tex` from the result files and builds both PDFs; `scripts/measure_d2_width.py` measures D2's strip width from the D2 release (not in git) into `generated/d2_strip_width.json` |
| `demo/`, `demo2/`, `demo3/` | static story pages (data exported by `model1_reassembly/demos/`) |
| `tests/` | unit tests (`uv run pytest`) |
| `MOVED.tsv` | old → new path of every file moved in the November 2026 restructure |

Scripts import each other by module name; each adds the project folders of both models
to `sys.path` itself. Run everything from the repository root.

## Reproduce

```bash
uv sync --extra dev
uv run pytest
python tools/fetch_data.py --list      # generated data sets (GitHub release `data-v1`)
```

Generated data (simulated shreds, training sets, test piles) is not in git. Download a set
with `tools/fetch_data.py <set>` (checksums verified), or rebuild it with the command
given for it in `model1_reassembly/DATA.md` or `model2_readable_page/DATA.md`.

1. Corpus: download the PDFs listed in `data_sources/sr_gov_sources.csv` and cut
   the listed pages (`python -m strip.datasets.sr_gov fetch|build`, see the module
   docstring). The checksums detect changed sources.
2. Simulated shreds: `python -m strip.shredder <pdf dir> <out> --preset 4mm`
   (`--help` lists every physical knob and `--damage realistic`).
3. Real benchmarks: S-MARQUES, S-ISRI-OCR and S-CDIP are third-party data
   (Paixão et al.); download them from their authors and convert with
   `src/strip/datasets/s_marques.py`, `s_isri_ocr.py` and `s_cdip.py`.
4. Train and evaluate: `src/strip/deep/train.py`, then
   `model1_reassembly/single_page/eval_seeds.py run --seed N` (calibration and benchmark exactly as in
   the paper) and `model1_reassembly/single_page/eval_seeds.py summary`.
5. Paper: `paper/full/build.sh` (needs `tectonic`); journal version `paper/journal/build.sh`;
   Model 2 paper `paper/model2/build.sh`.

Ordering one page of real strips (no ground truth): score them with
`python -m strip.deep.compat <scans> compat.npz`, then
`python -m strip.global_solve <scans> compat.npz solution.json --single-page`, which
orders every strip as one chain. `--mixed` is for piles of several pages: it cuts
the order into chains at `--break`, and at the default break it splits a single
page into several chains.

Everything runs on one Apple M-series laptop (PyTorch MPS). Large GPU jobs should
set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, so
an out-of-memory error stops the job instead of the machine.

## Toward real casework

The aim is a tool that can be used on real cases, not only a paper. What stands
between the current state and that:

- **Real Serbian paper.** No real shredded Serbian page has been run yet; the
  Serbian results are simulated. A blind test with a real shredder is written up in
  `model1_reassembly/docs/physical_protocol_shredder.md` but not yet run.
- **Calibration per shredder.** The probabilities hold on the real benchmarks, but
  not on shreds that look different from the training ones. A case should start
  by shredding and scanning a few known pages on the same shredder and scanner,
  then refitting the probabilities on them. Planned: a one-page procedure and a
  single command.
- **Review tool (planned).** A screen where a non-technical examiner checks joins
  in the order the system gives, least confident first, and each decision is
  recorded, with a stopping rule that does not need the ground truth.
- **Evidence package (planned).** One sealed output per case: the original scans
  and their checksums, the page order, each join's probability and likelihood
  ratio with the calibration data used, the review log (who checked what, and
  when), and the chain of custody of the physical strips.
- **Torn and folded strips.** Handled on a best-effort basis; the aim is to
  flag strips that do not fit and leave them out rather than force them into a page.

## What is released, and what is not

| Released | Not released |
|---|---|
| All code, paper sources and figures, under CC BY-NC 4.0 (all model files under `models/` included) | Generated data in git: it is a release asset instead (`data-v1`, see each model's `DATA.md`), and can be rebuilt from the source PDFs |
| The simulator and its settings | The third-party real benchmarks (get them from their authors) |
| The Serbian source PDFs (`data/sr_gov_pdfs/`, `data/sr_pile10k_pdfs/`, `data/train_pdfs/`, `data/sample_pdfs/`, `data/sr_probe/`), the demo data (`demo*/data/`) and example figures made from them; see [Source documents](#source-documents) for their terms | |
| The corpus as a source list with checksums, and the trained edge models: the current `models/deep/edgenet_r2_s{0,1,2}.pt` with `calibration_r2_s0.json` and the pile pipeline `models/scale/pipeline_r2.json`; the previous `edgenet_s0.pt` (`calibration_s0tta.json` is its single-page calibration, `calibration_s0.json` its pile default) | |
| The evaluation protocol, result scripts and paper sources | Reconstructions of any real material |

## Source documents

The Serbian pages come from public websites of state bodies, cities and public
enterprises; `data_sources/sr_gov_sources.csv` lists each page's URL, publisher,
checksum and the terms its site states. They are **not** under this repository's
CC BY-NC licence:

- Laws, regulations, decisions and other official materials of state bodies are not
  protected by copyright in Serbia (Zakon o autorskom i srodnim pravima, čl. 6). This
  covers most of the corpus, including pages whose site footer says "all rights
  reserved".
- 15 pages of the Fiscal Council (Фискални савет) are under
  [CC BY-NC-ND 3.0 RS](https://creativecommons.org/licenses/by-nc-nd/3.0/rs/): share
  them unchanged, with credit and not commercially.
- 144 pages are reports of the Government's Social Inclusion and Poverty Reduction
  Unit (© Inkluzija, no reuse licence stated), and 19 come from public enterprises
  (Putevi Srbije, Srbijagas). Whether they count as official materials is less clear;
  treat them as research use.

Simulated shreds and figures made from a page carry that page's terms.

## Responsible use

The system can reassemble anyone's shredded paper. Use it only on material you
are lawfully allowed to hold. For any reconstruction used as evidence, keep the
per-join probabilities, have a person confirm the uncertain joins, and keep a
record of who handled the physical strips and when. Cross-cut (confetti)
shredders and burned paper are out of scope.

## Licence

Everything in this repository (code, paper, figures and model weights) is under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): you may use, change and
share it for non-commercial purposes (research, teaching, journalism, civic and
volunteer work), as long as you credit Goran Miletić, link to this repository and say
what you changed. Commercial use, including selling it, offering it as a paid service or
building it into a commercial product, needs the author's written permission. To cite it, use `CITATION.cff` (GitHub's
"Cite this repository" button). The third-party data listed above is not covered.

## Author

Goran Miletić. An AI coding assistant (Claude, Anthropic) was used as a tool during
development; see [`AI_USE.md`](AI_USE.md).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md): work on a branch, open a pull request, and the
owner reviews before anything reaches `main`.
