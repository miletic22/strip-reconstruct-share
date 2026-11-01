#!/bin/sh
# Stage 2-style (A4 frame + gap filler) training lines for the three training sets.
for s in a b c; do
  uv run --no-project --with numpy --with opencv-python-headless --with scipy --with pymupdf --with rapidfuzz \
    --with torch python model2_readable_page/line_reader/make_compose_lines.py --set data/shred_sr_train_$s \
    --out data/stage2_lines/a4_$s --workers 10 --style a4 --renders a4,a4fill --seed $(printf '%d' "'$s") || exit 1
done
