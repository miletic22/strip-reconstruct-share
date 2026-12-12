#!/bin/sh
# Build the journal version of the Model 1 paper (paper.pdf, appendix.pdf). Needs tectonic.
# Inputs outside this folder: ../full/generated/fresh_numbers.tex and ../figs/. Two of those figures,
# ../figs/appendix_recon.pdf and ../figs/appendix_sim.pdf, are not in git (crops of third-party pages);
# make them first as described in ../full/README.md.
# Regenerating generated/ (optional; it is committed) needs the development repo's runs/:
#   DEV_REPO=/path/to/dev/repo uv run python paper/journal/tools/journal_data.py
# The Tippett curves (optional; otherwise the baseline ../figs/tippett.pdf is used) need run_pool:
#   see the docstring of tools/tippett_data.py and tools/tippett_jobs.txt
set -e
cd "$(dirname "$0")"
TECTONIC=${TECTONIC:-$(command -v tectonic || echo /opt/homebrew/bin/tectonic)}
"$TECTONIC" paper.tex
"$TECTONIC" appendix.tex
