# strip-reconstruct

_Last updated on 30 October 2026, 08:43 PDT._

Reassembling documents cut by a strip-cut shredder, with a calibrated
confidence for every join. Built for Serbian official documents (Cyrillic and
Latin), evaluated on public benchmarks of real shredded English and Portuguese
documents.

- An edge model trained **only on simulated Serbian shreds** is on par with the
  published state of the art on real shreds: single-page accuracy 97.8 ± 0.3%
  (S-MARQUES) and 97.6 ± 0.6% (S-ISRI-OCR) over three training seeds, against
  96.8% and 95.4% published.
- Every join gets a probability; on held-out benchmarks the calibration error is
  1.5–1.8%, and 99.9% join precision needs a person to check 26–41% of joins,
  least confident first.
- Mixed piles are sorted into pages by text-line fingerprints; a shortlist
  scorer handles a 10,648-strip pile on one laptop in 35 minutes.
- All Serbian shreds are simulated. Accuracy drops on strips that look different
  from the training ones, and torn or folded strips are largely unsolved. See
  the paper's limitations.

Paper: `paper/full/en.tex` (English) and `paper/full/sr.tex` (Serbian), built by
`paper/full/build.sh`; the built PDFs are `paper/full/en.pdf` and `sr.pdf`.

## How it works

```
PDF pages ─► simulated shredder and scanner (src/strip/shredder.py)
          ─► EdgeNet: per-edge embeddings, self-supervised (src/strip/deep/)
          ─► calibrated join log-odds (src/strip/deep/compat.py, calibrate.py)
          ─► page grouping by text-line fingerprints (src/strip/global_solve.py)
          ─► order: asymmetric / generalised TSP with LKH (src/strip/global_solve.py)
          ─► per-join posteriors (MCMC) and a review queue
```

Large piles: `src/strip/scale.py` scores a shortlist of 48 candidates per strip
instead of all pairs (validated against all-pairs scoring on 3,212 strips).

## Repository

| Path | What |
|---|---|
| `src/strip/` | library: contract, simulator, features, EdgeNet, calibration, solvers, evaluation |
| `scripts/` | experiments behind every number in the paper |
| `scripts/global_solve/` | solver, posterior, review-queue, page-grouping and damage studies |
| `scripts/scale/` | the 10,648-strip pile: build it, evaluate it |
| `scripts/paper_*.py` | paper figures, read from result files |
| `docs/evaluation_protocol.md` | roles of every dataset, fixed before the final measurements |
| `docs/damage_model.md` | what the damage simulator does |
| `data_sources/sr_gov_sources.csv` | the Serbian corpus as public URLs, page numbers and checksums |
| `paper/` | short and full paper; `paper/full/numbers.tex` holds every number with its source file |
| `tests/` | unit tests (`uv run pytest`) |

## Reproduce

```bash
uv sync --extra dev
uv run pytest
```

1. Corpus: download the PDFs listed in `data_sources/sr_gov_sources.csv` and cut
   the listed pages (`python -m strip.datasets.sr_gov fetch|build`, see the module
   docstring). The checksums detect changed sources.
2. Simulated shreds: `python -m strip.shredder <pdf dir> <out> --preset 4mm`
   (`--help` lists every physical knob and `--damage realistic`).
3. Real benchmarks: S-MARQUES, S-ISRI-OCR and S-CDIP are third-party data
   (Paixão et al.); download them from their authors and convert with
   `src/strip/datasets/s_marques.py`, `s_isri_ocr.py` and `s_cdip.py`.
4. Train and evaluate: `src/strip/deep/train.py`, then
   `scripts/eval_seeds.py run --seed N` (calibration and benchmark exactly as in
   the paper) and `scripts/eval_seeds.py summary`.
5. Paper: `paper/full/build.sh` (needs `tectonic`).

Everything runs on one Apple M-series laptop (PyTorch MPS). Large GPU jobs should
set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, so
an out-of-memory error stops the job instead of the machine.

## Toward real casework

The aim is a tool that can be used on real cases, not only a paper. What stands
between the current state and that:

- **Real Serbian paper.** No real shredded Serbian page has been run yet; the
  Serbian results are simulated. A blind test with a real shredder is written up in
  `docs/physical_protocol_shredder.md` but not yet run.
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
| All code, paper sources and figures, under CC BY 4.0 | Simulated shreds (most of `data/`, about 13 GB): regenerate them from the source PDFs with the simulator settings and seed stored in each set |
| The simulator and its settings | The third-party real benchmarks (get them from their authors) |
| The Serbian source PDFs (`data/sr_gov_pdfs/`, `data/sr_pile10k_pdfs/`, `data/train_pdfs/`, `data/sample_pdfs/`, `data/sr_probe/`); some sources state no licence or forbid redistribution | |
| The corpus as a source list with checksums, and the trained edge model (`models/deep/edgenet_s0.pt`; `calibration_s0tta.json` is the paper's calibration, a copy of `runs/deep/s0tta/calibration.json`, and `calibration_s0.json` is the default of `strip.scale`) | |
| The evaluation protocol, result scripts and paper sources | Reconstructions of any real material |

## Responsible use

The system can reassemble anyone's shredded paper. Use it only on material you
are lawfully allowed to hold. For any reconstruction used as evidence, keep the
per-join probabilities, have a person confirm the uncertain joins, and keep a
record of who handled the physical strips and when. Cross-cut (confetti)
shredders and burned paper are out of scope.

## Licence

Everything in this repository (code, paper, figures and model weights) is under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): you may use, change and
share it, including commercially, as long as you credit Goran Miletić, link to this
repository and say what you changed. To cite it, use `CITATION.cff` (GitHub's
"Cite this repository" button). The third-party data listed above is not covered.

## Author

Goran Miletić. Some code, experiments or drafts were produced with the assistance of
an AI coding assistant (Claude, Anthropic); the author reviewed them and takes
responsibility for them.
