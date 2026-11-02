# Model 2: data

Code and source PDFs are in git. Generated data is not: it is published as release
assets, with checksums, and can also be rebuilt from the source PDFs with the commands
below.

```bash
python tools/fetch_data.py --list                 # what is available
python tools/fetch_data.py stage2_frozen_test     # download, verify SHA-256, unpack in place
```

Release tag `data-v1`; each set is one `<set>.tar.zst` archive, split into
`<set>.tar.zst.partNN` pieces of at most 2 GB, unpacking to the paths below.

`tools/fetch_data.py` uses `gh release download` (you need access to this private repo)
and checks every file against `SHA256SUMS` in the release.

Terms: every set is made from the Serbian source PDFs. A set carries the terms of the pages
it was made from (see the root README, "Source documents"). Sets built from third-party
data are not shipped.

## Sets

Commands use `P="uv run --with rapidfuzz --with pymupdf --with scikit-learn --with scipy python"`
and `M=model2_readable_page`. "Seed 97/98/99" means set a/b/c (the character code of the
letter).

| Set (release asset) | Path | Size | Role | Built from | Rebuild |
|---|---|---|---|---|---|
| `stage2_frozen_test` | `runs/stage2/frozen_test` | 249 MB | **test, run once**: 25 documents, 59 pages, 4 mm strips, fully mixed | the 59 test PDFs (`data/sr_gov_pdfs/test`) | `$P $M/pipeline_eval/make_frozen_test.py` (seed 303; the ground truth's SHA-256 is in `frozen.json`) |
| `stage2_kill_dev` | `runs/stage2/kill_dev` | 160 MB | dev: 40 held-out documents, true and Stage 1 order | held-out training PDFs | `$P $M/pipeline_eval/make_kill_set.py --docs 40 --out runs/stage2/kill_dev` (seed 202) |
| `stage2_lines_train` | `data/stage2_lines/train_{a,b,c}` | 1.9 GB | reader training: oracle-placed line crops | `data/shred_sr_train_{a,b,c}` (Model 1 DATA.md) | `$P $M/line_reader/make_lines.py --set data/shred_sr_train_$s --out data/stage2_lines/train_$s --workers 14 --seed <97/98/99>` |
| `stage2_lines_compose` | `data/stage2_lines/compose_{a,b,c}` | 1.1 GB | reader training: lines cut from Stage 1-style pages | same | `$P $M/line_reader/make_compose_lines.py --set data/shred_sr_train_$s --out data/stage2_lines/compose_$s --seed <97/98/99>` |
| `stage2_lines_a4` | `data/stage2_lines/a4_{a,b,c}` | 1.6 GB | reader training: lines from A4-frame pages, with and without filler | same | `$M/line_reader/run_a4_lines.sh` (`--style a4 --renders a4,a4fill`, seed 97/98/99) |
| `stage2_lines_dev` | `data/stage2_lines/dev`, `dev_j25` | 118 MB | reader dev | `kill_dev` | `$P $M/line_reader/make_lines.py --set runs/stage2/kill_dev --out data/stage2_lines/dev --jitter 0` and `... --out data/stage2_lines/dev_j25 --jitter 2.5 --modes ink` |
| `stage2_fill_train` | `data/stage2_fill/train`, `train_a`, `train_c` | 2.7 GB | filler training pairs (input, cover, target) | `data/shred_sr_train_{a,b,c}` | `$P $M/gap_filler/make_fill_data.py --set data/shred_sr_train_b --out data/stage2_fill/train --exclude_heldout`; for a and c `--out data/stage2_fill/train_$s`; then `$P $M/gap_filler/fill_align.py <dir>` on each |
| `stage2_fill_dev` | `data/stage2_fill/dev` | 113 MB | filler dev | `kill_dev` | `$P $M/gap_filler/make_fill_data.py --set runs/stage2/kill_dev --out data/stage2_fill/dev`, then `fill_align.py` |

Rebuilt sets match the released ones in content but not byte for byte: image encoders and
worker scheduling differ between machines. Every number in the reports was measured on
the released versions.

## Not shipped (third-party; get them from their authors)

| Data | Used for | How to get it |
|---|---|---|
| D2 real shreds (Paixão et al.) and ISRI-OCR scans | filler real-shred adaptation (`data/stage2_fill/d2`) and the real-shred evaluation | download both (Model 1 DATA.md, "Real benchmarks"), then `$M/gap_filler/match_isri.py` and `$M/gap_filler/d2_pairs.py --out data/stage2_fill/d2` |
| SrbAI dictionaries | word correction | `git clone https://github.com/Serbian-AI-Society/SrbAI data/external/srbai/repo && git -C data/external/srbai/repo checkout 717cae1f1cb57f2365d517ae6c10a554d0f3091d` (MIT) |
| `jerteh/gpt2-orao` | word correction | downloaded from Hugging Face on first use, at the pinned revision |
| Tesseract `srp`, `srp_latn`, `eng` | standard-OCR baseline only | from [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) at commit `e12c65a`, into `models/tessdata/` |

### Pinned versions

Every reported Model 2 number used these versions. Other versions may give different numbers;
word correction (+0.10 word recall) depends on the first two.

| Dependency | Version | Where it is pinned |
|---|---|---|
| `jerteh/gpt2-orao` | Hugging Face revision `a7dfec6b4290bcb48e579e13e39d20d0ea574449` | `word_correction/lm_fix.py` (`ORAO_REV`), passed to `from_pretrained` |
| SrbAI | git commit `717cae1f1cb57f2365d517ae6c10a554d0f3091d` (19 Apr 2023) | `word_correction/lexicon_fix.py` (`SRBAI_REV`); a different checkout prints a warning |
| Tesseract | 5.5.3 (leptonica 1.87.0) | not checked by code |
| tessdata_best | commit `e12c65a915945e4c28e237a9b52bc4a8f39a0cec` (9 Mar 2024) | checksums below |

```
b090f9bb22366d9b4b0cb6baa2136c4f75e992ddba01ecb78240896e359e4072  models/tessdata/srp.traineddata
9bc6caa2ad9daf1706bf4c21741992dd5a334e9ff64cfc1ecd32aa43dd7a150c  models/tessdata/srp_latn.traineddata
8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba  models/tessdata/eng.traineddata
```

Check them with `shasum -a 256 models/tessdata/{srp,srp_latn,eng}.traineddata`.

## Inputs Model 2 needs from Model 1

- A shredded set with `manifest.json`, `pieces/` and (for scoring) `ground_truth.json`.
- EdgeNet join scores, computed on first run from `models/deep/edgenet_s0.pt` into
  `runs/stage2/<set>_compat.npz`.
- Model 1's page grouping (`solve_pages`), run by `pipeline_eval/phase1_pages.py`. Or pass a
  Model 1 solution with `--solution`.
