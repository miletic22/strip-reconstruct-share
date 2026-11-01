#!/bin/sh
# Stage 1 -> Stage 2 on the dev pile, three ways, then whole-pile readability.
# Run from the repo root. Writes model2_readable_page/out_pile_*/ (not committed).
set -e
UVA="uv run --with rapidfuzz python -W ignore"
for cfg in "pages_known:--all --solution runs/stage2/kill_dev_solution_auto.json" "mixed:--all --solution runs/stage2/kill_dev_pages.json"; do
  name=${cfg%%:*}; arg=${cfg#*:}
  if [ "$name" = "true" ]; then arg="--all"; fi
  $UVA model2_readable_page/page_frame/a4_compose.py $arg --out model2_readable_page/out_pile_$name/a4 > /dev/null
  $UVA model2_readable_page/gap_filler/fill_apply.py --model runs/stage2/fill_v2/fill.pt --pages model2_readable_page/out_pile_$name/a4 --out model2_readable_page/out_pile_$name/fill > /dev/null
  $UVA model2_readable_page/pipeline_eval/eval_pile.py --pages model2_readable_page/out_pile_$name/fill
  $UVA model2_readable_page/pipeline_eval/eval_pile.py --pages model2_readable_page/out_pile_$name/a4 --glob "*_a4_fit.png"
done
