#!/bin/sh
# The one-time final evaluation (configuration fixed on the dev pile, 30 Oct 2026):
# frozen test set (5 configurations) and the 10,648-strip pile, through both phases.
cd "$(dirname "$0")/../.."
# --strip-mm 4: the shredder's nominal width, which the frozen run took from generator_params.json
# (also 4.0); run_pipeline.py no longer reads that file.
RP="uv run --with rapidfuzz --with pymupdf --with transformers --with scikit-learn python model2_readable_page/pipeline_eval/run_pipeline.py --strip-mm 4"
F=runs/stage2/frozen_test
O=runs/stage2/final
mkdir -p $O
$RP --set $F --order stage1 --words lm+sm --out $O/frozen_full                                  >  $O/log.txt 2>&1
for cfg in nowords:"--words none" nofill:"--filler none --words lm+sm" true:"--order true --words lm+sm" today:"--filler none --words none --reader tesseract"; do
  name=${cfg%%:*}; args=${cfg#*:}
  mkdir -p $O/frozen_$name
  [ -f $O/frozen_full/stage1_pages.json ] && cp $O/frozen_full/stage1_pages.json $O/frozen_$name/
  $RP --set $F --order stage1 $args --out $O/frozen_$name                                        >> $O/log.txt 2>&1
done
# The 10k pile reuses a stored Stage 1 solution from the earlier simulator and pile solver (71.9% of
# joins found), not the current large-pile Model 1 (model1_reassembly/large_piles/).
$RP --set data/sr_pile10k --solution runs/scale/sr_pile10k_solution.json --orient --words lm+sm --out $O/pile10k_full >> $O/log.txt 2>&1
echo done >> $O/log.txt
