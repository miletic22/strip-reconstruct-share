#!/bin/sh
# 5-fold cross-validation of real-damage fine-tuning of the gap filler on the D2 pairs.
# Each fold: start from fill_v2, train on simulated pages + the other folds' real pages
# (half the patches real), test on the fold's real pages. Run from the repo root.
set -e
PAGES=$(ls data/stage2_fill/d2/*_in.png | xargs -n1 basename | sed 's/_in.png//' | tr '\n' ' ')
set -- $PAGES
ALL="$*"
i=0
for fold in 0 1 2 3 4; do
  test=""; train=""
  k=0
  for p in $ALL; do
    if [ $((k % 5)) -eq $fold ]; then test="$test,$p"; else train="$train,$p"; fi
    k=$((k + 1))
  done
  test=${test#,}; train=${train#,}
  out=runs/stage2/fill_cv/fold$fold
  [ -f $out/fill.pt ] && [ -n "$(grep 'step 1500' $out.log 2>/dev/null)" ] || uv run python model2_readable_page/gap_filler/fill_train.py --train data/stage2_fill/train,data/stage2_fill/train_a,data/stage2_fill/train_c \
      --init runs/stage2/fill_v2/fill.pt --lr 2e-4 --steps 1500 --out $out \
      --real data/stage2_fill/d2 --real_train $train --real_frac 0.5 > $out.log 2>&1 || { mkdir -p $out; uv run python model2_readable_page/gap_filler/fill_train.py --train data/stage2_fill/train,data/stage2_fill/train_a,data/stage2_fill/train_c --init runs/stage2/fill_v2/fill.pt --lr 2e-4 --steps 1500 --out $out --real data/stage2_fill/d2 --real_train $train --real_frac 0.5 > $out.log 2>&1; }
  echo "fold $fold test $test"
  uv run python model2_readable_page/gap_filler/fill_eval.py --pages data/stage2_fill/d2 --model $out/fill.pt --only $test | tail -1
  uv run python model2_readable_page/gap_filler/fill_eval.py --pages data/stage2_fill/d2 --model runs/stage2/fill_v2/fill.pt --only $test | tail -1
done
