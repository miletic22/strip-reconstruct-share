#!/bin/sh
# Stage 1 -> Stage 2 on the dev pile, three ways, then whole-pile readability.
# Run from the repo root. Writes scripts/ocr_probe/out_pile_*/ (not committed).
set -e
UVA="uv run --with rapidfuzz python -W ignore"
for cfg in "pages_known:--all --solution runs/stage2/kill_dev_solution_auto.json" "mixed:--all --solution runs/stage2/kill_dev_pages.json"; do
  name=${cfg%%:*}; arg=${cfg#*:}
  if [ "$name" = "true" ]; then arg="--all"; fi
  $UVA scripts/ocr_probe/a4_compose.py $arg --out scripts/ocr_probe/out_pile_$name/a4 > /dev/null
  $UVA scripts/ocr_probe/fill_apply.py --model runs/stage2/fill_v2/fill.pt --pages scripts/ocr_probe/out_pile_$name/a4 --out scripts/ocr_probe/out_pile_$name/fill > /dev/null
  $UVA scripts/ocr_probe/eval_pile.py --pages scripts/ocr_probe/out_pile_$name/fill
  $UVA scripts/ocr_probe/eval_pile.py --pages scripts/ocr_probe/out_pile_$name/a4 --glob "*_a4_fit.png"
done
