# Fresh-document blind test (design, written 2 Nov 2026 before any document was shredded)

A test of Model 1 with EdgeNet r2 on Serbian official documents that no model, calibration or
setting has seen. Report only: nothing is chosen or tuned on it. Model 2 is left for later.

## Documents

- About 500 documents, published as open-access PDFs by public bodies. Mostly the National
  Assembly (adopted acts, laws, bills, reports), plus the City of Niš, the City of Kragujevac and
  the Energy Agency (AERS). Collected with `fresh_docs/collect.py`: research User-Agent,
  robots.txt honoured, one request per 1.1 s per site.
- **Never seen before.** A document is dropped if its URL or file SHA256 is in any earlier corpus
  (`data/external/sr_gov/meta/downloads.jsonl`, every `sources.csv`). A page is dropped if its
  text matches a page of `sr_gov_pdfs` (train or test), `sr_pile10k_pdfs` or `train_pdfs`
  (`sr_gov.text_key`).
- **Pages.** The same rules as the training corpus (`sr_gov.judge`): a real Serbian text layer,
  no scans, no broken fonts, no blank forms. A document is dropped entirely if any page has a
  personal ID number (JMBG) or names a private person. At most 2 pages per document.
- **Script.** Documents are split about 50/50 between Serbian Cyrillic and Serbian Latin. Where
  the Assembly publishes an act in both scripts, one version is taken, chosen by a hash of the
  act, never both.

## Shredding: 9 settings, the same pages in each

`make_profile_sets.py fresh <setting>`, 4 mm strips, pile mode: half the strips turned and
blank strips kept, as in the test piles. Multipliers on the tuned shredder (`sideways_sets_v2`
base):

| Setting | Profile |
|---|---|
| `low` | every knob × 0.5 (gentlest corner of the R = 2 range) |
| `tuned` | every knob × 1 (the shredder v1 was trained on) |
| `high` | every knob × 2 (harshest corner) |
| `n1`, `n2`, `n3` | the profiles of dev piles `dev_n1`–`n3` |
| `m0`, `m1`, `m2` | the three profiles of `dev_nmulti` |

## Blind heaps (`fresh_docs/blind.py make`)

- **Four heaps per setting**, each about 250 pages (about 13,000 strips, the pile size run
  before). Each document stays in one heap; documents are dealt to heaps by hash, so every heap
  mixes publishers and scripts.
- **Model input:** `input/<setting>/heap<k>/` holds only `manifest.json` and `pieces/`. Every
  strip gets a new random ID and is copied in random order, so no order shows in names, the
  manifest or file times.
- **Answer keys:** `answers/<setting>/heap<k>/` holds the ground truth, the feed truth, the
  shredder settings and an ID map. No model reads it.

## Model 1 run (not yet run; waits for Goran)

```bash
uv run python model1_reassembly/large_piles/solve_pile.py <root>/input/<setting>/heap<k> \
    <root>/model1/<setting>/heap<k> --pipeline models/scale/pipeline_r2.json
uv run python model1_reassembly/fresh_docs/blind.py score <root> <setting> heap<k>
```

This is the frozen r2 pipeline with the feed detector routing on its own; there is no feed
truth in the input.

## Measures (per heap, then per setting)

- Join precision and recall against the true joins.
- The review share for 99% and 99.9% precision.
- Routing: the share of strips sent to the sideways pipeline (all strips are normal feed).

Results are reported per setting, per script and per publisher. A v1 run of the same heaps is
optional, for reference.
