#!/bin/sh
# Builds both versions from the one numbers file. The Serbian numbers file is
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
tectonic en.tex
tectonic sr.tex
