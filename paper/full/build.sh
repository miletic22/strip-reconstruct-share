#!/bin/sh
# Builds every version from the one numbers file (and the blind-test tables, fresh_tables.py). The Serbian numbers file is
# generated: decimal point -> decimal comma, thousands separator -> dot.
set -e
cd "$(dirname "$0")"
python3 - <<'PY'
import re
s = open("numbers.tex", encoding="utf-8").read()
s = s.replace("{,}", "\x00")                                  # thousands separators
s = re.sub(r"(?<=\d)\.(?=\d)", "{,}", s)                      # decimals: 97.4 -> 97{,}4
s = s.replace("\x00", ".").replace("pending", "u toku")
open("numbers_sr.tex", "w", encoding="utf-8").write(s)
PY
python3 fresh_tables.py
tectonic en.tex
tectonic sr.tex
tectonic en_main.tex
tectonic en_appendix.tex
tectonic sr_main_radna_verzija.tex && mv sr_main_radna_verzija.pdf sr_main.pdf
tectonic sr_dodatak.tex
