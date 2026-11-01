# Model 2: how each weight file was trained

Four weight files ship in `models/stage2/`:

| File | Use |
|---|---|
| `rec_v3.pt` | line reader used for every final result |
| `fill_v3.pt` | gap filler used for every final result |
| `rec_noleak.pt` | the reader before fine-tuning: step 1 below, and the reader behind the dev-set word-correction experiments |
| `fill_v2.pt` | the simulation-only filler: step 2 below; it renders the `a4fill` training lines and is the start of `fill_v3` |

All were trained on an Apple M-series laptop (PyTorch MPS). Commands are given from the repository root. `P` stands for the scripts'
extra dependencies:

```bash
P="uv run --with rapidfuzz --with pymupdf --with scikit-learn --with scipy python"
M=model2_readable_page
```

Leak rule: documents in EdgeNet's held-out split (`sha1(doc) % 1000 / 1000 < 0.12`,
`heldout()` in `word_correction/lexicon_fix.py`) are dev documents. Every training set
excludes them (`--exclude_heldout`). The frozen test documents are a separate set of 59
test PDFs that no training ever saw.

## `models/stage2/rec_v3.pt`: line reader (CRNN, 206 characters)

Conv stack → BiLSTM → CTC, line height 32 px. The character set is stored inside the
checkpoint. Data: [DATA.md](DATA.md) sets `stage2_lines/*`.

| Step | Command | Result |
|---|---|---|
| 1. From scratch, leak-free (`rec_noleak`) | `$P $M/line_reader/train_lines.py --train data/stage2_lines/compose_a,data/stage2_lines/compose_b,data/stage2_lines/compose_c,data/stage2_lines/train_a,data/stage2_lines/train_b,data/stage2_lines/train_c --exclude_heldout --dev data/stage2_lines/dev_j25 --out runs/stage2/rec_noleak --epochs 4 --bs 64 --lr 1.5e-3` | 143,578 lines, 4 epochs, about 1.7 h; dev line CER: clean 0.022, ink 0.098 |
| 2. Fine-tune with A4-frame lines (`rec_v3`, shipped) | `$P $M/line_reader/train_lines.py --train data/stage2_lines/a4_a,data/stage2_lines/a4_b,data/stage2_lines/a4_c,data/stage2_lines/compose_a,data/stage2_lines/compose_b,data/stage2_lines/compose_c,data/stage2_lines/train_a,data/stage2_lines/train_b,data/stage2_lines/train_c --exclude_heldout --init runs/stage2/rec_noleak/model.pt --dev data/stage2_lines/dev_j25 --out runs/stage2/rec_v3 --epochs 2 --bs 64 --lr 5e-4` | 2 epochs, about 1 h; dev line CER: clean 0.021, ink 0.090 |

Then `cp runs/stage2/rec_v3/model.pt models/stage2/rec_v3.pt`. Seed: `torch.manual_seed(0)`
in `train_lines.py`. MPS kernels are not bit-exact, so a retrain matches to within noise,
not byte for byte.

## `models/stage2/fill_v3.pt`: gap filler (U-Net, 1.9 M parameters)

Input: the page, the paper cover and the editable zone (the gaps ± 5 px). Output: the page.
Only the zone is used. L1 loss in the zone, ink weighted ×1.5. Data: [DATA.md](DATA.md) sets
`stage2_fill/*`. Seed 0.

| Step | Command | Result (dev zone L1; leaving gaps blank = 0.061) |
|---|---|---|
| 1. Pilot (`fill_v1`) | `$P $M/gap_filler/fill_train.py --train data/stage2_fill/train --dev data/stage2_fill/dev --out runs/stage2/fill_pilot` (lr 1e-3; its train.log ends at step 5,000) | 0.040 |
| 2. More simulated pages (`fill_v2`) | `$P $M/gap_filler/fill_train.py --train data/stage2_fill/train,data/stage2_fill/train_a,data/stage2_fill/train_c --init runs/stage2/fill_pilot/fill_v1.pt --lr 3e-4 --steps 6000 --out runs/stage2/fill_v2` | 0.036 |
| 3. Real-shred adaptation, 5-fold CV (evaluation only) | `$M/gap_filler/fill_cv_d2.sh`: each fold starts from v2 and fine-tunes 1,500 steps on simulated pages plus the other folds' real D2 pages (`--real_frac 0.5`) | real D2, 19 pages: red-ink precision 0.83 (0.77–0.90), lost ink restored 0.67 (0.61–0.76) |
| 4. Shipped (`fill_v3`) | `$P $M/gap_filler/fill_train.py --train data/stage2_fill/train,data/stage2_fill/train_a,data/stage2_fill/train_c --init runs/stage2/fill_v2/fill.pt --lr 2e-4 --steps 2000 --out runs/stage2/fill_v3 --real data/stage2_fill/d2 --real_train <all 19 D2 page names> --real_frac 0.5` | simulated dev: red-ink precision 0.904, lost-ink recall 0.777 |

Then `cp runs/stage2/fill_v3/fill.pt models/stage2/fill_v3.pt`.

**Step 4 needs the D2 pairs**, which are derived from third-party data (Paixão et al.'s D2
real shreds registered onto ISRI-OCR scans). They are not shipped; rebuild them with
`$M/gap_filler/d2_pairs.py --out data/stage2_fill/d2` after downloading both datasets
(see [DATA.md](DATA.md)).

## What is not trained

- Word correction uses the SrbAI dictionaries (`Serbian-AI-Society/SrbAI`, MIT; clone it to
  `data/external/srbai/repo`, see [DATA.md](DATA.md)) and the pretrained `jerteh/gpt2-orao`
  (downloaded from Hugging Face on first use) as they are.
- Page grouping and strip order come from Model 1.

The investigation behind every choice above (what was tried, what failed and why) is in
[docs/readable_pdf_investigation.md](docs/readable_pdf_investigation.md) §6.2–6.5.
