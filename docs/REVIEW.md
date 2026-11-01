# Cross-review log

Before release, each model and the November 2026 restructure were cross-checked against
their result files in an AI-assisted review pass (Claude; see [`AI_USE.md`](../AI_USE.md)).
Both checks used the same AI model, so they catch slips, not shared blind spots.

## Model 2 (1 Nov 2026)

Scope:
- every Model 2 headline number against its result file;
- `run_pipeline.py` (leak exclusion, scoring, intervals);
- the Model 2 quickstart;
- the restructure, spot-checked on Model 1 scripts.

All runs were read-only.

**Numbers.** Every row of the frozen-test table and the 10k-pile result match the
`result.json` they come from: pooled recall, intervals, median, pile recall and precision.

| # | Finding | Outcome |
|---|---|---|
| 1 | The held-out rule (`sha1(doc) % 1000 / 1000 < 0.12`) is the same as EdgeNet's validation split, and the lexicon counts read only non-held-out training PDFs | confirmed, no change |
| 2 | `jerteh/gpt2-orao` was pretrained on Serbian web text and may have seen the public test documents. This could inflate word correction's +0.10 | added to MODEL_CARD caveats; "no model saw" changed to "none of our training saw" |
| 3 | 7 test pages near-duplicate a training page (character 5-gram Jaccard ≥ 0.5, Model 1's protocol); are they in the frozen test? | yes, all 7. Recomputed without them (24 documents): 0.706 (0.616–0.782), unchanged. Row added to MODEL_CARD |
| 4 | Scoring drops one-letter words. Precision is reported only per pile, so recall alone could be raised by emitting extra words | both stated in the Model 2 README and MODEL_CARD; pile precision 0.73 shown next to the headline |
| 5 | Bootstrap over documents, not pages, is the right unit | confirmed |
| 6 | Words on merged page images count for the majority document only, which is conservative | confirmed |
| 7 | Quickstart used `tools/fetch_data.py` before it existed and before the release exists | `tools/fetch_data.py` added; release data-v1 published (30 files, 30.8 GB) and checked from a fresh clone: fetched sets byte-identical to the originals, mixed-pile links all resolve; the quickstart also gives the rebuild command |
| 8 | Quickstart used bare `python` | changed to `uv run python` |
| 9 | Extra dependencies passed as `--with` flags | `stage2` extra added to `pyproject.toml` (rapidfuzz, rich); `uv sync --extra dev --extra stage2` |
| 10 | First-run downloads not listed | listed: gpt2-orao (2.9 GB), SrbAI dictionaries, Tesseract `srp`/`srp_latn` (baseline only) |
| 11 | Model 2 needs Model 1's weights | stated in the quickstart |
| 12–13 | `solve_pile.py` calls the moved scripts correctly; `pile_ci.py` reproduces the sideways test pile (92.6%, 98.35%, 11.5%) after the move | confirmed |
| 14 | `large_piles/pile_tilt.py` still points at `runs/scale/pile_tilt_cal.json` (unused, not shipped) | left as is; noted in Model 1 DATA.md |
| 15 | `solve_pile.py`, `run_pile.py`, `pile_rerank.py`, `pile_ci.py` parse `sys.argv` by hand, so `--help` errors; `physical_tests/fit.py` needs an unshipped run output | pre-existing, not caused by the move; listed in Model 1 DATA.md |
| A–E | `AI_USE.md` overstated the checks: Model 1's piles were rerun after each freeze; the cross-review is not independent; unit tests cover only part of the library; intervals do not cover simulator fidelity | all corrected in `AI_USE.md` |

## Model 1 (1 Nov 2026)

Scope:
- every number in `model1_reassembly/MODEL_CARD.md` and the Model 1 part of `docs/RESULTS.md`,
  checked against `model1_reassembly/results/*.json`;
- `TRAINING.md` and `DATA.md` against the weights and data the repository ships;
- the mixed-pile data set.

**Numbers.** These match their files:
- the 9 large-pile cells (joins found, joins right, review share, with intervals);
- single-page accuracy on S-MARQUES (97.8 ± 0.3) and S-ISRI-OCR (97.6 ± 0.6);
- sideways test C (94.7%);
- the feed detector (97.8 / 98.9 / 97.5 / 99.7%; mixed pile 95.9%, 413 misrouted);
- perfect-routing joins found (94.8%).

| # | Finding | Outcome |
|---|---|---|
| R1 | Calibration error 1.5–1.8% and review share 26–41% cited `seeds_summary.json`, which holds neither. They come from `posterior_learned.json` (MCMC ECE: 1.8% S-MARQUES, 1.5% S-ISRI-OCR) and `review_complete.json` (41%, 35.5%, 25.7%). "26–41%" includes the simulated Serbian test, not only real benchmarks | both files shipped and cited; values confirmed; the model card and the root README now give the split (36–41% real, 26% simulated Serbian) |
| R2 | The EdgeNet calibration uses S-CDIP (third-party) as a development check | `DATA.md` lists which Model 1 results need third-party data; no large-pile result does |
| R3 | Weights behind reported numbers were not shipped: `rhythm_s0.pt` (part of the frozen sideways system, test C), `edgenet_s1.pt` and `edgenet_s2.pt` with their calibrations (the 3-seed results), `edgenet_s0_sideways.pt` (the intermediate step in TRAINING §3) | added to `models/deep/` (`calibration_s1tta.json`, `calibration_s2tta.json` from `runs/deep/s{1,2}tta/`) |
| R4 | The mixed test pile's 12,274 piece links were absolute paths into the owner's checkout | `make_pile_mixed.py` now writes relative links. The data release ships its JSON files only, and `tools/fetch_data.py` rebuilds the links after fetching both source piles. Checked: the rebuild gives a byte-identical manifest and feed truth, and ground truth with identical content |
| R5 | `docs/RESULTS.md` pointed at old doc paths | fixed |
