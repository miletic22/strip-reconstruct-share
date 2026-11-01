# Model 1: data

Every Serbian data set here is a **simulated** shred of public Serbian government PDFs. The
PDFs are in git (`data/sr_gov_pdfs/`, `data/sr_pile10k_pdfs/`, `data/train_pdfs/`,
`data/sample_pdfs/`, `data/sr_probe/`); their sources, checksums and terms are in
`data_sources/sr_gov_sources.csv` and the README's "Source documents" section. Simulated
shreds and figures made from a page carry that page's terms.

Generated sets are too large for git. They are published as GitHub Release assets on this
repository (tag `data-v1`), as tar + zstd archives split into parts of at most 1.9 GB, with
`SHA256SUMS`. Download and check them with:

```bash
uv run python tools/fetch_data.py <set>        # e.g. sr_pile_sideways
```

Each set can also be rebuilt from the PDFs with the command and seed given below. The
simulator settings of every shred set are stored with it (`generator_params.json`), so a
rebuild can be checked against the original.

## Split of the source documents

- `data/sr_gov_pdfs/` has a `train` and a `test` split by document (510 / 59 pages).
- Inside `train`, documents with `sha1(doc_id) % 1000 / 1000 < 0.12` are held out from
  training and used for validation and calibration (`TRAINING.md`).
- Every test set and test pile below uses only test-split documents. Every dev pile and
  training set uses only training-side documents.

## Sets

Priority 1 sets are what every reported number was measured on. Priority 2 sets are needed
to retrain. Priority 3 sets are large training caches; ship them only if exact retraining
matters more than download size.

| Set (release asset `data-v1/<set>.tar.zst.partNN`) | Role | Contents | Seed | Size | Rebuild |
|---|---|---|---|---|---|
| `sr_pile_normal_v2` | test pile, normal feed | `data/sr_pile_normal_v2`: 193 held-out pages, 10,664 strips | 2025 | 0.87 GB | `large_piles/make_pile_normal_v2.py` |
| `sr_pile_sideways` | test pile, sideways | `data/sr_pile_sideways` (193 pages, 13,823 strips) + its rotated page PDFs `data/sr_pile_sideways_pdfs` | 2024 | 0.92 GB | `large_piles/make_pile_sideways.py` |
| `sr_pile_mixed_v2` | test pile, mixed feeds | manifest and ground truth only (12,274 strips); its pieces are links into the two piles above | hash of page id | 0.01 GB | `large_piles/make_pile_mixed.py data/sr_pile_mixed_v2 --v2` (needs both piles) |
| `sr_pile10k` | test pile, normal feed, original simulator | `data/sr_pile10k` (193 pages, 10,648 strips); also Model 2's 10k-pile result | 2024 | 0.84 GB | `large_piles/make_pile.py` |
| `sr_devpile_normal_v2` | dev pile, normal feed | `data/sr_devpile_normal_v2` (151 training-side pages, 8,418 strips); the re-scorer is fitted here | 3031 | 0.66 GB | `large_piles/make_pile_normal_v2.py dev` |
| `sr_devpile_sideways` | dev pile, sideways | `data/sr_devpile_sideways` (151 training-side pages, 10,678 strips) | 3030 | 0.66 GB | `large_piles/make_pile_sideways.py --dev` |
| `shred_sr_test` | single-page test | `data/shred_sr_test` and `data/shred_sr_test_far` (59 pages each) | 909, 939 | 0.61 GB | `python -m strip.shredder data/sr_gov_pdfs/test <out> --preset 4mm --seed N` |
| `shred_sr_damaged` | damage study | `data/shred_sr_test_damaged`, `data/shred_sr_dev_damaged` (`--damage realistic`) | 919, 1919 | 4.78 GB | same, with `--damage realistic` |
| `sr_single_normal` | single-page dev and test, 4 mm | `runs/deep/sr_dev_4mm`, `runs/deep/sr_test_4mm` | as stored | 0.38 GB | `python -m strip.shredder` |
| `sr_single_sideways` | single-page sideways dev, dev v2, tests A, B, C | `runs/deep/sr_dev_sideways*`, `sr_test_4mm_sideways`, `sr_testB_sideways`, `sr_testC_sideways_v2`, each with its rotated PDFs (`*_pdfs`) | as stored | 1.62 GB | `sideways_feed/sideways_sets.py`, `sideways_sets_v2.py` |
| `sr_train2` | training: feed detector, contour calibration; source of the sideways dev pile | `runs/deep/sr_train_normal_v2` (seed 4040), `runs/deep/sr_train_sideways_v2` (seed 13), with their PDFs | 4040, 13 | 1.87 GB | `sideways_feed/feed_train_set.py`, `sideways_sets_v2.py` |
| `shred_sr_train` | training-side shreds, 510 pages × 3 seeds; also read by Model 2's `make_fill_data.py` | `data/shred_sr_train_a/b/c` | 101, 202, 303 | 6.95 GB | `python -m strip.shredder data/sr_gov_pdfs/train <out> --preset 4mm --seed N` |
| `edgenet_cache_v1` (priority 3) | EdgeNet v1 training cache | `runs/deep/cache/sr_v1`, `sr_v2` (3,250 pages of edge bands) | – | 16.8 GB | `python -m strip.deep.bands`; ⚠ exact options not recorded, so this copy is the only exact one |
| `edgenet_cache_sideways` (priority 3) | sideways EdgeNet training cache | `runs/deep/cache/sr_sideways`; `sr_sideways_only` is relative links into it | 5 | 10.1 GB | `python -m strip.deep.bands data/sr_gov_pdfs/train --out runs/deep/cache/sr_sideways --real-copies 2 --relayouts 2 --sideways 0.5 --seed 5` |

Sizes are on disk before compression. Priority 1 is about 11 GB, priority 2 about 9 GB,
priority 3 about 27 GB.

## Third-party data (not shipped)

The real-shred benchmarks belong to their authors (Paixão et al.): **S-MARQUES**,
**S-ISRI-OCR** and **S-CDIP** (D1–D3). **RVL-CDIP** and the other sets under
`data/external/` are also third party. Download them from their authors and convert with
`src/strip/datasets/s_marques.py`, `s_isri_ocr.py`, `s_cdip.py` and `rvl_cdip.py`.

Results computed from them are not shipped either, for example the raw edge scores
`runs/deep/s0tta/<set>_raw.npz`. Rebuild them with `python -m strip.deep.compat` (see
`TRAINING.md`, step 2). `physical_tests/` needs these files, so it runs only after the
benchmarks are downloaded.

Three Model 1 parts need third-party data: the single-page benchmark results, the EdgeNet calibrations (`TRAINING.md` step 2
uses S-CDIP as its development check) and `physical_tests/`. Everything else, including
every large-pile result, needs only the Serbian sets above.

## Results files

The small JSON files behind every number in `MODEL_CARD.md` are in `results/` (copied from
`runs/`, where the scripts write them).
