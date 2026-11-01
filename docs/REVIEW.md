# Cross-review log

Two AI sessions built this repository: one for Model 1 (reassembly), one for Model 2
(readable page). Before sharing, each one reviewed the other's model and the November 2026
restructure. Both sessions are the same AI model (Claude), so this review is not
independent. It catches slips, not shared blind spots. See [`AI_USE.md`](../AI_USE.md).

## Model 2, reviewed by the Model 1 session (1 Nov 2026)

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
| 7 | Quickstart used `tools/fetch_data.py` before it existed and before the release exists | `tools/fetch_data.py` added; the quickstart says "once data-v1 is published" and gives the rebuild command |
| 8 | Quickstart used bare `python` | changed to `uv run python` |
| 9 | Extra dependencies passed as `--with` flags | `stage2` extra added to `pyproject.toml` (rapidfuzz, rich); `uv sync --extra dev --extra stage2` |
| 10 | First-run downloads not listed | listed: gpt2-orao (2.9 GB), SrbAI dictionaries, Tesseract `srp`/`srp_latn` (baseline only) |
| 11 | Model 2 needs Model 1's weights | stated in the quickstart |
| 12–13 | `solve_pile.py` calls the moved scripts correctly; `pile_ci.py` reproduces the sideways test pile (92.6%, 98.35%, 11.5%) after the move | confirmed |
| 14 | `large_piles/pile_tilt.py` still points at `runs/scale/pile_tilt_cal.json` (unused, not shipped) | left as is; noted in Model 1 DATA.md |
| 15 | `solve_pile.py`, `run_pile.py`, `pile_rerank.py`, `pile_ci.py` parse `sys.argv` by hand, so `--help` errors; `physical_tests/fit.py` needs an unshipped run output | pre-existing, not caused by the move; listed in Model 1 DATA.md |
| A–E | `AI_USE.md` overstated the checks: Model 1's piles were rerun after each freeze; the cross-review is not independent; unit tests cover only part of the library; intervals do not cover simulator fidelity | all corrected in `AI_USE.md` |

## Model 1, reviewed by the Model 2 session

*Pending: to be filled in before the pull request is merged.*
