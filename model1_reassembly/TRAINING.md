# Model 1: how each weight file was made

Run everything from the repository root with `uv run`. Training uses PyTorch on Apple MPS
(falls back to CPU). Run heavy jobs one at a time, through `tools/run_pool.py`, which starts
work only while CPU and RAM are below 75%. Large GPU jobs should also set
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`.

Commands are copied from the run records. Where a step was not recorded exactly, this file
says so (⚠). Data sets named here are described in [DATA.md](DATA.md).

## Held-out documents

One rule decides which source documents are held out, in Model 1 and Model 2 alike:
`sha1(doc_id) % 1000 / 1000 < 0.12` (`src/strip/deep/train.py`, `PageStore`, `--val-frac 0.12`).
Training never reads those documents. Calibration is fitted on them. The test documents
(`data/sr_gov_pdfs`, split `test`) are a separate set and are never read in training or
calibration.

## 1. EdgeNet v1, seed 0: `models/deep/edgenet_s0.pt`

Self-supervised: the bottom edge of strip k and the top edge of strip k+1 of the same
simulated page are positives; every other pairing in the batch is a negative.

1. Training caches, edge bands of simulated shreds of the training documents:
   `runs/deep/cache/sr_v1` (1,406 pages, 60 documents) and `runs/deep/cache/sr_v2`
   (1,844 pages, 90 documents), built with `python -m strip.deep.bands` (pages from the PDFs
   plus re-laid-out copies). ⚠ The exact `bands` options for sr_v1 and sr_v2 were not
   recorded; later caches used `--real-copies 3 --relayouts 3 --seed N`.
2. Train (2,902 train pages from 135 documents, 348 validation pages from 15 documents):
   ```bash
   uv run python -m strip.deep.train a --cache runs/deep/cache/sr_v1 runs/deep/cache/sr_v2 \
       --out models/deep/edgenet_s0.pt --steps 6000 --eval-every 1000 --seed 0
   ```
   Defaults: two plain CNNs (`src/strip/deep/model.py`, width 32, 24-row bands), dim 64, lr 2e-3, 16 groups × 10 strips per batch, 512 px crops.
   About 56 minutes on an M-series laptop (`runs/deep/train_a.log`). Seeds 1 and 2 use the
   same command with `--seed 1` / `--seed 2` (`edgenet_s1.pt`, `edgenet_s2.pt`, not shipped).

Seeds 1 and 2 (`edgenet_s1.pt`, `edgenet_s2.pt`): the same command with `--seed 1` / `--seed 2`
and the matching `--out`; about 1 h 55 min each (`runs/deep/train_a_s1.log`). Their
calibrations: `single_page/eval_seeds.py run --seed N --stage calibrate`, which writes
`runs/deep/s{N}tta/calibration.json`, copied to `models/deep/calibration_s{N}tta.json`.

## 2. Calibrations: `models/deep/calibration_s0tta.json`, `calibration_s0.json`

Logistic calibration of EdgeNet scores to join log-odds, fitted on 6 synthetic sets of
20 validation pages (15 held-out documents), with S-CDIP as the development check:

```bash
uv run python -m strip.deep.calibrate --cache runs/deep/cache/sr_v1 runs/deep/cache/sr_v2 \
    --edgenet models/deep/edgenet_s0.pt --out runs/deep/s0tta/calibration.json \
    --dev data/s_cdip runs/deep/s0tta/s_cdip_raw.npz
cp runs/deep/s0tta/calibration.json models/deep/calibration_s0tta.json
```

The raw S-CDIP scores come first: `python -m strip.deep.compat data/s_cdip runs/deep/s0tta/s_cdip_raw.npz --edgenet models/deep/edgenet_s0.pt`
(mirror TTA on, no calibration). The full benchmark procedure per seed is
`single_page/eval_seeds.py run --seed N`.

⚠ `calibration_s0.json` (the `strip.scale` default) has the same settings (20 pages × 6 sets,
15 documents, S-CDIP dev) but different weights; its exact command was not recorded.

**Held-out reliability in the shipped calibration files is optimistic.** Every shipped
`calibration_*.json` was written when `calibrate.py` drew each set from all validation pages
by its own permutation. The "held-out" half of the sets therefore shared pages with the fit
half: 10 of 57 distinct held-out pages (18%) for the v1 files, and 13 of 34 (38%) for
`calibration_s0_sidewaysonly.json`. Every held-out document (15 of 15, and 16 of 19 sideways)
also had pages in the fit. `calibrate.py` now splits the validation documents once into
disjoint fit and held-out halves (8 / 7 documents for v1, 10 / 10 sideways, no page in two
held-out sets). The shipped files were not refitted. A refit gives a new calibration, fitted
on half the documents, and changes every downstream log-odds. It is the author's decision,
since the frozen pile and single-page results use the current files. With the same commands
as above, it writes `fit_docs` and `heldout_docs` into the file.

## 3. Sideways EdgeNet: `models/deep/edgenet_s0_sidewaysonly.pt`

Two fine-tuning steps from `edgenet_s0.pt`:

1. Cache with half the pages fed sideways:
   ```bash
   uv run python -m strip.deep.bands data/sr_gov_pdfs/train --out runs/deep/cache/sr_sideways \
       --real-copies 2 --relayouts 2 --sideways 0.5 --workers 10 --seed 5
   ```
   (2,016 pages). `runs/deep/cache/sr_sideways_only` is the index of its sideways pages only
   (1,030 pages, 207 documents); ⚠ the filtering command was not recorded.
2. Mixed-feed fine-tune, then sideways only:
   ```bash
   uv run python -m strip.deep.train a --cache runs/deep/cache/sr_sideways \
       --init models/deep/edgenet_s0.pt --out models/deep/edgenet_s0_sideways.pt \
       --steps 3000 --lr 5e-4 --eval-every 1000 --prefetch
   uv run python -m strip.deep.train a --cache runs/deep/cache/sr_sideways_only \
       --init models/deep/edgenet_s0_sideways.pt --out models/deep/edgenet_s0_sidewaysonly.pt \
       --steps 5000 --lr 5e-4 --eval-every 1000 --prefetch
   ```
   About 26 minutes each (`runs/deep/train_a_s0_sideways*.log`).
3. Calibration: `models/deep/calibration_s0_sidewaysonly.json`
   ```bash
   uv run python -m strip.deep.calibrate --cache runs/deep/cache/sr_sideways_only \
       --edgenet models/deep/edgenet_s0_sidewaysonly.pt \
       --out models/deep/calibration_s0_sidewaysonly.json --pages 15
   ```

Frozen in `docs/sideways_frozen.md`.

## 3b. Line-rhythm model: `models/deep/rhythm_s0.pt`

Trained on the sideways training cache (933 train pages, 97 validation pages; the held-out
documents follow the same 0.12 rule):

```bash
uv run python -m strip.deep.rhythm train --cache runs/deep/cache/sr_sideways_only \
    --out models/deep/rhythm_s0.pt --steps 3000
```

Defaults: batch 4 pages, lr 2e-3, seed 0. About 30 minutes (`runs/deep/train_rhythm.log`;
best validation same-page top-1 34.7%: rhythm alone is weak, and it is used only in
combination). Scoring a set: `python -m strip.deep.rhythm score <dataset> <out.npz> --model
models/deep/rhythm_s0.pt`.

The combination for sideways single pages (`comb2_edge_rhythm_contour.json`) is a logistic
regression on dev2 pairs within a page; features are each term (edge llr, rhythm logit,
contour llr), each term times the log ink at the cut, and the log ink. It and the sideways
contour calibration (`contour_cal.json`) are fitted by `sideways_feed/sideways_eval.py` on the
dev sets only. Frozen in `docs/sideways_frozen.md` and `docs/sideways_frozen_v2.md`.

## 4. Feed detector: `models/feed_net.pt`

CNN on 32 × 256 windows (up to 6 per strip, most inked first; each also turned 180°),
12 epochs, on the two training-side sets `runs/deep/sr_train_normal_v2` (train2 pages fed
normally, seed 4040, made by `sideways_feed/feed_train_set.py`) and
`runs/deep/sr_train_sideways_v2`:

```bash
uv run python -m strip.feed_net train     # -> models/feed_net.pt
uv run python -m strip.feed_net eval      # -> runs/sideways/feed_net.json
```

The training and test sets are listed in `src/strip/feed.py` (`TRAIN`, `DEV`, `TEST`).

## 5. Pile contour calibration: `models/scale/pile_contour_cal.json`

Logistic on pooled contour features (σ 64 px, pool 4, window 32), fitted on
`runs/deep/sr_train_sideways_v2` by `large_piles/pile_contour.py` the first time it runs
without a calibration file (pooled top-1 on that set: 74.7%, stored in the file).

## 6. Pile re-scorers: `models/scale/pile_rerank_*.joblib`

Gradient-boosted classifier on the shortlisted pairs of a **dev pile**; never fitted on the
pile it is applied to. First build the dev pile's shortlist and contour evidence
(`strip.scale`, then `large_piles/pile_contour.py`), then:

```bash
# sideways, 9 features (frozen, freeze 3)
uv run python model1_reassembly/large_piles/pile_rerank.py fit data/sr_devpile_sideways \
    runs/scale/sr_devpile_sideways_contour.npz --model models/scale/pile_rerank_sideways9.joblib
# normal feed, 9 features
uv run python model1_reassembly/large_piles/pile_rerank.py fit data/sr_devpile_normal_v2 \
    runs/scale/sr_devpile_normal_v2_contour.npz --model models/scale/pile_rerank_normal.joblib
```

`pile_rerank.joblib` (7 features) is the same fit before the roughness features were added.
Held-out dev top-1 among shortlisted candidates (fit on the dev pages with even sha1 parity of
the page id, scored on the others): 97.6% sideways, 98.7% normal feed, 9 features. Frozen in
`docs/sideways_pile_frozen.md` (freeze 3) and `docs/normal_pile_v2_frozen.md`.

## 7. Pile join calibration: `models/scale/pile_join_cal_*.json`

A Platt map from a join's margin confidence to a calibrated score, one per feed, fitted on the
frozen solution of that feed's dev pile (no re-solving):

```bash
uv run python model1_reassembly/large_piles/join_cal.py fit data/sr_devpile_normal_v2 \
    runs/scale/devn9_0.4_15_-1_solution.json models/scale/pile_join_cal_normal.json
uv run python model1_reassembly/large_piles/join_cal.py fit data/sr_devpile_sideways \
    runs/scale/devs9_2_15_-1_solution.json models/scale/pile_join_cal_sideways.json
```

The form (Platt rather than isotonic) was chosen by page-disjoint cross-validation on the dev
piles. Test reliability: `docs/pile_join_calibration.md`.

## 8. Robustness round (r2): `models/scale/pipeline_r2.json`

Every model of the r2 pipeline, refitted across shredder profiles (`docs/robustness_plan.md`,
choices and SHA256s in `docs/robustness_frozen.md`). Every heavy step ran through
`tools/run_pool.py --cap 80 --hard 90`; EdgeNet steps with
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`.

Data (Phase 1). `runs/robust/pile_base_params.json` is the 4 mm pile setting
(`sideways_sets_v2` base); every page or case draws its own profile within ×/÷ 2 of it:

```bash
# EdgeNet caches: one profile per page
uv run python -m strip.deep.bands data/sr_gov_pdfs/train --out runs/robust/cache/sr_r2 \
    --real-copies 2 --relayouts 2 --workers 8 --seed 32 --spreads 0.1 \
    --base-params runs/robust/pile_base_params.json --profile-range 2
uv run python -m strip.deep.bands data/sr_gov_pdfs/train --out runs/robust/cache/sr_r2_sideways \
    --real-copies 2 --relayouts 2 --sideways 0.5 --workers 8 --seed 35 --spreads 0.1 \
    --base-params runs/robust/pile_base_params.json --profile-range 2
uv run python model1_reassembly/sideways_feed/sideways_only_cache.py \
    runs/robust/cache/sr_r2_sideways runs/robust/cache/sr_r2_sideways_only
# dev piles (held-out documents; seeds in make_profile_sets.DEV) and training cases
uv run python model1_reassembly/large_piles/make_profile_sets.py dev <dev_n1|...|dev_mixed> data/sr_robust
```

EdgeNet r2, three seeds, then the sideways fine-tune of seed 0 (as §3):

```bash
uv run python -m strip.deep.train a --cache runs/robust/cache/sr_r2 --out models/deep/edgenet_r2_s<N>.pt \
    --steps 6000 --eval-every 1000 --seed <N> --resume                    # N = 0, 1, 2
uv run python -m strip.deep.train a --cache runs/robust/cache/sr_r2_sideways --init models/deep/edgenet_r2_s0.pt \
    --out models/deep/edgenet_r2_s0_sideways.pt --steps 3000 --lr 5e-4 --eval-every 1000 --prefetch --resume
uv run python -m strip.deep.train a --cache runs/robust/cache/sr_r2_sideways_only --init models/deep/edgenet_r2_s0_sideways.pt \
    --out models/deep/edgenet_r2_s0_sidewaysonly.pt --steps 5000 --lr 5e-4 --eval-every 1000 --prefetch --resume
```

Calibrations. The single-page part comes from `strip.deep.calibrate` with the disjoint document
split (`single_page/eval_seeds.py run --stage all --raw` for the normal model;
`strip.deep.calibrate --cache runs/robust/cache/sr_r2_sideways_only --pages 15` for the sideways
one). `large_piles/edge_pile_cal.py fit <base> <out> <pile> <sparse.npz> ...` adds the pile block
`a·L + b + c·log(m − 1)`, fitted on the edge-only shortlists (`strip.scale`) of the four dev
piles of that feed, -> `models/deep/calibration_r2_s0.json`, `calibration_r2_s0_sidewaysonly.json`.

Contour calibrations, flips on, on three training pools per feed:

```bash
uv run python model1_reassembly/large_piles/pile_contour.py fit models/scale/pile_contour_cal_r2_<feed>.json \
    data/sr_robust/train_<feed>_pool0 data/sr_robust/train_<feed>_pool1 data/sr_robust/train_<feed>_pool2 \
    --cache-dir runs/robust/contour/cache
```

Re-scorers, cross-fitted over the dev piles of each feed (5 folds by page). The full fit is the
pipeline model; the fold models give out-of-fold scores on the dev piles and are kept in
`models/scale/oof/` so the join calibration below can be reproduced:

```bash
uv run python model1_reassembly/large_piles/solve_pile.py data/sr_robust/<dev> runs/robust/dev_oracle/<dev> \
    --pipeline models/scale/pipeline_r2.json --oracle-feed --until contour
uv run python model1_reassembly/large_piles/pile_rerank.py crossfit runs/robust/rerank/pile_rerank_r2_<feed>.joblib 5 \
    runs/robust/dev_oracle/<dev>/<dev>_<feed> runs/robust/dev_oracle/<dev>/<dev>_<feed>_contour.npz ... \
    --cache-dir runs/robust/rerank/cache_<feed>
cp runs/robust/rerank/pile_rerank_r2_<feed>.joblib models/scale/
```

Join calibrations, on the routed dev solves with out-of-fold re-scores (the mixed-feed dev
pile is in both):

```bash
uv run python model1_reassembly/large_piles/solve_pile.py data/sr_robust/<dev> runs/robust/dev/<dev> \
    --pipeline models/scale/pipeline_r2.json --no-join-cal \
    --oof normal=models/scale/oof/pile_rerank_r2_normal.joblib,sideways=models/scale/oof/pile_rerank_r2_sideways.joblib
uv run python model1_reassembly/large_piles/join_cal.py fit-many models/scale/pile_join_cal_r2_<feed>.json \
    runs/robust/dev/<dev>/<dev>_<feed> runs/robust/dev/<dev>/<dev>_<feed>_solution.json ...
uv run python tools/weights_sums.py --write
```

The feed detector stays `models/feed_net.pt`: `feed_net_r2.pt`
(`uv run python -m strip.feed_net train runs/robust/feed/train_sets.json models/feed_net_r2.pt runs/robust/feed/cache`)
routed `dev_n1` as mixed (`large_piles/feed_route_report.py`), so it is kept only for reference.

## Reproducing the results

| Result | Command |
|---|---|
| Single-page benchmarks, 3 seeds | `single_page/eval_seeds.py run --seed N`, then `summary --seeds 0 1 2` |
| A large pile, end to end | `large_piles/solve_pile.py <pile> <out_dir>` (`--oracle-feed` for perfect routing) |
| 95% intervals for a pile | `large_piles/pile_ci.py <pile> <out_dir>/*_solution.json` |
