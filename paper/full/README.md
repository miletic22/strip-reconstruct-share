# Paper

"Reassembling Strip-Shredded Documents with Calibrated Confidence", in English and Serbian, each
as a main text and an appendix.

| File | What |
|---|---|
| `en_main.tex`, `en_appendix.tex` | English main text and appendix |
| `sr_main.tex`, `sr_dodatak.tex` | Serbian main text and appendix |
| `en_main.pdf`, `en_appendix.pdf`, `sr_main.pdf`, `sr_dodatak.pdf` | the built papers (attached to release v2.0) |
| `numbers.tex` | every number in the text, each with its source file |
| `fresh_tables.py` | writes the blind-test numbers and tables from `model1_reassembly/results/fresh_docs_model1.json` |
| `generated/` | written by `build.sh`; do not edit by hand |
| `build.sh` | builds all four PDFs |

Figures are in `../figs/` (Serbian labels in `../figs/sr/`).

## Building

```bash
paper/full/build.sh
```

It needs `tectonic`. It writes `generated/numbers_sr.tex` (decimal commas), runs
`fresh_tables.py`, then builds the four PDFs.

Two figures are not in git, because they show crops of third-party pages. Make them first:

```bash
uv run --with matplotlib python model1_reassembly/paper_tools/paper_appendix.py paper/figs/appendix_sim.pdf
uv run --with matplotlib python model1_reassembly/paper_tools/paper_reconstruct.py paper/figs/appendix_recon.pdf
FIG_LANG=sr uv run --with matplotlib python model1_reassembly/paper_tools/paper_appendix.py paper/figs/sr/appendix_sim.pdf
FIG_LANG=sr uv run --with matplotlib python model1_reassembly/paper_tools/paper_reconstruct.py paper/figs/sr/appendix_recon.pdf
```
