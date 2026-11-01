#!/bin/sh
# Static build of the story page for hosting (e.g. mileticgoran.com/iseceno/):
# copies demo3/ with only the data files the page loads. Run scripts/export_demo3.py first.
set -e
cd "$(dirname "$0")/.."
OUT=${1:-dist/iseceno}
rm -rf "$OUT"; mkdir -p "$OUT/data"
cp demo3/index.html demo3/style.css demo3/app.js "$OUT/"
python3 - "$OUT" <<'PY'
import json, shutil, sys
out = sys.argv[1]
d = json.load(open("demo3/data/story.json"))
need = {"data/story.json", "data/page0_damaged.jpg"}
for p in d["pages"]:
    need |= {p["sprite"], p["intact"], p["hi"], p["hiclean"]}
if d.get("seam"): need.add(d["seam"]["img"])
if d.get("pile"): need.add(d["pile"]["atlas"])
for f in sorted(need):
    shutil.copy(f"demo3/{f}", f"{out}/{f}")
print(len(need), "data files")
PY
du -sh "$OUT"
