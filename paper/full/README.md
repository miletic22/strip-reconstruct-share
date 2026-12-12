# Paper

"Reassembling Strip-Shredded Documents with Calibrated Confidence", in English and Serbian, each
as a main text and an appendix.

The English version (`en_main.tex`, `en_appendix.tex`) was revised on 12 December 2026, in the
same format: it now reports the blind-test results of the journal version (`../journal/`), with
the references checked and an AI-use statement. The Serbian version (`sr_main.tex`,
`sr_dodatak.tex`) has **not** been updated yet and still matches release v2.0.

| File | What |
|---|---|
| `en_main.tex`, `en_appendix.tex` | English main text and appendix |
| `sr_main.tex`, `sr_dodatak.tex` | Serbian main text and appendix |
| `en_main.pdf`, `en_appendix.pdf`, `sr_main.pdf`, `sr_dodatak.pdf` | the built papers (attached to release v2.0) |
| `numbers.tex` | every number in the text, each with its source file (shared with the Serbian build) |
| `capstone_numbers_main.tex`, `capstone_numbers_appendix.tex` | number overrides and extra macros for the revised English version |
| `../journal/generated/` | journal numbers and blind-test tables that `en_main.tex` reads (written by `../journal/tools/journal_data.py`) |
| `fresh_tables.py` | writes the blind-test numbers and tables from `model1_reassembly/results/fresh_docs_model1.json` |
| `generated/` | written by `build.sh`; do not edit by hand |
| `build.sh` | builds all four PDFs |

Figures are in `../figs/` (Serbian labels in `../figs/sr/`).

## Building

```bash
paper/full/build.sh
```

It needs `tectonic`. It writes `generated/numbers_sr.tex` (decimal commas), runs
`fresh_tables.py`, then builds the four PDFs. To build only the English version:

```bash
cd paper/full && tectonic en_main.tex && tectonic en_appendix.tex
```

Two figures are not in git, because they show crops of third-party pages. Make them first:

```bash
uv run --with matplotlib python model1_reassembly/paper_tools/paper_appendix.py paper/figs/appendix_sim.pdf
uv run --with matplotlib python model1_reassembly/paper_tools/paper_reconstruct.py paper/figs/appendix_recon.pdf
FIG_LANG=sr uv run --with matplotlib python model1_reassembly/paper_tools/paper_appendix.py paper/figs/sr/appendix_sim.pdf
FIG_LANG=sr uv run --with matplotlib python model1_reassembly/paper_tools/paper_reconstruct.py paper/figs/sr/appendix_recon.pdf
```
