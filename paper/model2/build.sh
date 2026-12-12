#!/bin/sh
# Rebuild numbers, figures and both PDFs (main.pdf, appendix.pdf). Reads result files of this
# repository only (model2_readable_page/results/); runs no model. Needs python3 and tectonic.
set -e
cd "$(dirname "$0")"
python3 scripts/paired_frozen.py
python3 scripts/gen_numbers.py
python3 scripts/gen_appendix_tables.py
TECTONIC=${TECTONIC:-$(command -v tectonic || echo /opt/homebrew/bin/tectonic)}
"$TECTONIC" main.tex
"$TECTONIC" appendix.tex
