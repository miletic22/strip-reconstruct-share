# Model 2 model card: readable page

## Intended use

Turn strips that Model 1 has grouped and ordered into a page image a person can read, plus
a text layer for search. The image is for an **investigator reading the document**. Strips
are at their true positions, and ink inferred at the cuts is drawn in red.

**Out of scope:**
- the red ink as evidence of what was printed;
- the text layer as a transcript, since words in it can be wrong;
- cross-cut (confetti) shreds, torn or burnt paper;
- handwriting;
- languages other than Serbian (Cyrillic and Latin), except the English real-shred check below.

## Components

| File | What | Size | Trained on |
|---|---|---|---|
| `models/stage2/fill_v3.pt` | gap filler, U-Net, 1.9 M parameters | 7.8 MB | 553 simulated Serbian pages + 19 real English shredded pages (D2) |
| `models/stage2/rec_v3.pt` | line reader, CRNN + CTC, 206 characters | 21 MB | about 226,000 simulated cut-damaged Serbian line crops (143,578 oracle and Stage 1-style lines + 82,742 A4-frame lines) |
| SrbAI dictionaries, `jerteh/gpt2-orao` | word correction | – | not trained here (third-party, used as is) |

How each was trained: [TRAINING.md](TRAINING.md). Data: [DATA.md](DATA.md).

## Results

All Serbian results are on **simulated** 4 mm strip shreds of documents that none of our
training saw (see the caveat on gpt2-orao below). Word recall = share of a document's words
of 2 or more letters (multiset) that appear in the text read off that document's page
images. One-letter words (и, у, с, а, о, к, в) are not counted. The 95% intervals are bootstrap over documents.
Source files are given in [docs/RESULTS.md](../docs/RESULTS.md).

**Frozen test** (25 documents, 59 pages, fully mixed pile, evaluated once):

| | Word recall per document |
|---|---|
| Standard OCR (Tesseract) on Model 1's page | 0.22 (0.19–0.25) |
| **Model 1 → Model 2** | **0.71 (0.62–0.78)**; pile precision 0.73 |
| without word correction | 0.60 (0.51–0.67) |
| without the gap filler | 0.69 (0.61–0.76) |
| with the true strip order | 0.77 (0.72–0.82) |
| 10k-strip pile of the same documents, older Stage 1 solution (see below) | 0.78 (0.74–0.81) |
| without the 7 test pages that near-duplicate a training page (24 documents) | 0.71 (0.62–0.78) |

The 10k pile row reuses a stored Stage 1 solution (`runs/scale/sr_pile10k_solution.json`) from the
earlier simulator and the earlier pile solver (71.9% of all joins found), not the current
large-pile Model 1. It is not comparable with Model 1's current pile results.

**Paired differences** over the 25 documents:
- word correction: +0.10 (+0.09 to +0.12);
- filler: +0.01 (−0.00 to +0.03), not significant for machine reading;
- perfect order: +0.07 (+0.01 to +0.13).

**Real shreds** (19 English pages, D2, a real strip-cut shredder; 5-fold cross-validation):
- of the red ink the filler adds, 0.83 (0.77–0.90) is real ink;
- 0.67 (0.61–0.76) of the lost ink is restored;
- Tesseract word recall improves by +3.8 points (+1.9 to +5.6).

## Known failure modes

- **False words.** 27 of every 100 words in the text layer are not in the document, and
  56% of those are real dictionary words. The text is a search index, not a transcript.
- **Latin script and numbers read worse:** 0.68 and 0.74 recall, against 0.81 for Cyrillic
  words of 4+ letters. Tables with small print are the weakest pages.
- **Red strokes can complete a letter wrongly**, e.g. «поиоодког» for «природног».
- **Merged or split pages from Model 1** carry into Model 2; words then land in the wrong
  document.

## Caveats

- **Possible pretraining overlap.** `jerteh/gpt2-orao` was pretrained on Serbian web text.
  The test documents are public government PDFs, so some may be in its pretraining data.
  This could inflate the +0.10 from word correction. We cannot check it.
- **One test run, one simulator.** The intervals cover the sampling of documents only. They
  do not cover how faithfully the simulator reproduces a real shredder.

- **No real Serbian shreds have been tested.** The filler's real-shred check is English,
  with about 7 mm strips.
- **Machine word recall is assumed to track human legibility; this is not yet checked.**
  A blind-reading pack is ready (`reports/make_blind_pack.py`) but has not been run with
  people.
- **Inferred ink is marked by colour only in `_red.png`.** Nothing in that file enforces the
  marking, and:
  - inside the filler's zone (a band around each cut) every pixel is the network's output; only
    pixels at least 40 grey levels darker than the scan are painted red, so smaller changes are
    not marked;
  - the line reader reads the filled page, so `texts.json` includes words the filler completed;
  - the strips are resampled (rotation, per-strip stretch fit, lifted cut edges), so no output
    pixel is a scanner pixel.

  The run also writes `_a4.png`, the same strips with no filler pixels, and `_zone.png`, a mask of
  every pixel the filler wrote. Keep those and the original scans as the record. The
  original-pixel PDF design in `docs/readable_pdf_investigation.md` §2.1 (scan crops as image
  XObjects, byte for byte) is not implemented.

## Ethics and data

- Source documents are public Serbian government pages. Their terms are in the root
  README, "Source documents".
- The optional `word_correction/jev_fix.py` sends text lines to a hosted API (TypeSafe
  Jev). Do not use it on case material without the owner's approval. It is off by default.
