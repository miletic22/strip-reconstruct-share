# Model 2: readable page

Model 1 (`model1_reassembly/`) decides which strips form a page and in what order.
Model 2 turns that into a page a person can read, plus a searchable text layer:

```
Model 1 order and page groups
 ─► page_frame      strips at true spacing on an A4/Letter frame, per-strip stretch and shift
 ─► gap_filler      U-Net draws the ink lost at each cut, always in red (a guess, not the scan)
 ─► line_reader     CRNN reads each text line of the page
 ─► word_correction nearest dictionary word (SrbAI) + local Serbian GPT-2, numbers never changed
 ─► page image (grey = scan, red = inferred) + text
```

Results (frozen test, 25 unseen documents, simulated 4 mm shreds, run once): 71% of a
document's words read correctly (95% CI 62–78%) against 22% for standard OCR on Model 1's
page. Full numbers and caveats: [MODEL_CARD.md](MODEL_CARD.md).

![Model 1 output and Model 2 output, the same lines](../docs/img/pipeline_zoom.jpg)

## Quickstart (5 minutes)

From the repository root:

```bash
uv sync --extra dev --extra stage2
uv run pytest                                          # all pass, 1 skipped
uv run python tools/fetch_data.py stage2_frozen_test   # the frozen test pile (release data-v1)
# or rebuild it from the source PDFs instead:
#   uv run python model2_readable_page/pipeline_eval/make_frozen_test.py
uv run python model2_readable_page/pipeline_eval/run_pipeline.py \
    --set runs/stage2/frozen_test --strip-mm 4 --out runs/stage2/try
```

`--strip-mm` is the shredder's nominal strip width (4 mm for the frozen test). Without it the
width is estimated from the strips. The simulator's `generator_params.json` is never read.

This runs Model 1 (page grouping and strip order, with `models/deep/edgenet_s0.pt`) and then
Model 2 (`models/stage2/fill_v3.pt`, `rec_v3.pt`), end to end. **Model 2 needs Model 1's
weights.** It writes `runs/stage2/try/pages/*_red.png` (and `*_a4.png`, `*_zone.png`: the page without filler pixels and the filler mask), `texts.json` and `result.json`. Run it
from the repo root, because paths are relative to it. It takes about 15 minutes on an Apple
M-series laptop.

**First run downloads and installs:**
- **`jerteh/gpt2-orao`** from Hugging Face (2.9 GB), for word correction. Skip it with
  `--words lex` or `--words none`.
- **The SrbAI dictionaries:**
  `git clone https://github.com/Serbian-AI-Society/SrbAI data/external/srbai/repo`, then
  `git -C data/external/srbai/repo checkout 717cae1` (MIT).
- **Tesseract with `srp` and `srp_latn`, only for the standard-OCR baseline**
  (`--reader tesseract`). Install Tesseract 5 (`brew install tesseract`), then put
  `srp`, `srp_latn` and `eng` from
  [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) into `models/tessdata/`.

The versions every reported number used (gpt2-orao revision, SrbAI commit, tessdata
commit and checksums) are pinned in [DATA.md](DATA.md#pinned-versions).

**How results are scored:** a document's words of 2 or more letters, as a multiset.
One-letter Serbian words (и, у, с, а, о, к, в) are not counted. Recall is reported per
document; precision is reported for the whole pile only. On the frozen test, pile precision
is 0.73, so 27% of the words shown are wrong.

## Projects

| Folder | What | Main entry points |
|---|---|---|
| `core/` | helpers every project imports: page rendering and cut geometry (`cut_cost.py`, `kill_test.py`), line finding and Tesseract baseline (`e2e.py`) | – |
| `page_frame/` | A4 frame, per-strip stretch and shift fit | `a4_compose.py` |
| `gap_filler/` | training pairs, flow alignment, U-Net training and evaluation, real-shred (D2) adaptation | `make_fill_data.py`, `fill_align.py`, `fill_train.py`, `fill_eval.py`, `fill_cv_d2.sh` |
| `line_reader/` | line crops with labels, CRNN training and evaluation | `make_lines.py`, `make_compose_lines.py`, `train_lines.py`, `eval_lines.py` |
| `word_correction/` | lexicon and language-model correction; `jev_fix.py` calls a hosted API (TypeSafe Jev), optional and off by default | `lexicon_fix.py`, `lm_fix.py` |
| `pipeline_eval/` | the end-to-end runner, test sets, final evaluation and error breakdown | `run_pipeline.py`, `make_frozen_test.py`, `run_final.sh`, `error_breakdown.py` |
| `reports/` | example PDFs, before/after panels, blind-reading pack, training dashboard | `make_examples_sr.py`, `before_after.py`, `make_blind_pack.py` |
| `archive/` | early probes, superseded; kept for the record | – |
| `docs/` | the full investigation, with every experiment and number | `readable_pdf_investigation.md` |

Scripts import each other by module name (`from a4_compose import build`); each script adds
the project folders of both models to `sys.path` itself, so run them as files from the repo
root.

## Rules of this model

- **Red is never evidence.** Ink the filler adds is drawn red; never blend it into the scan.
- **The text is an index, the image is the record.** 27% of the words in the text layer are
  wrong on the frozen test, half of them real words.
- **Numbers are never corrected.**
- **No page images or text go to a hosted API** without the owner's explicit approval
  (`jev_fix.py` needs `TYPESAFE_API_KEY` in `.env`; never commit it).
- **The frozen test is evaluated once.** Tune on `kill_dev` (dev), never on `frozen_test`.

See also: [TRAINING.md](TRAINING.md) (how each weight file was made),
[DATA.md](DATA.md) (every dataset, how to get or rebuild it), [MODEL_CARD.md](MODEL_CARD.md).
