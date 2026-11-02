# Contributing

Thanks for helping. This is a private research repository; the owner, Goran Miletić
(@miletic22), reviews every change.

## Workflow

1. **Never push to `main`.** Create a branch from `main`: `git switch -c <your-name>/<topic>`.
2. Make small commits with messages that say what changed and why.
3. Open a pull request. Fill in the template. CI runs the unit tests and a lint check.
4. The owner reviews and merges. Address comments with new commits; don't force-push a
   branch someone is reviewing.

## Who works on what

| Area | Folders | Typical owner |
|---|---|---|
| Model 1 (reassembly) | `src/strip/`, `model1_reassembly/` | ML engineer |
| Model 2 (readable page) | `model2_readable_page/` | ML engineer |
| Packaging, CI, tools, apps, demos | `pyproject.toml`, `.github/`, `tools/`, `demo*/` | software engineer |

Start with the model's `README.md` (quickstart), then `TRAINING.md`, `DATA.md` and
`MODEL_CARD.md`.

## Rules that protect the results

- **Frozen test sets are evaluated once.** Tune on the dev sets named in
  `docs/evaluation_protocol.md` and each model's `DATA.md`. Before a new test run, commit the
  settings (a `*_frozen*.md` note) first, then run the test once.
- **Numbers come from scripts.** A number in a document must come from a result file a
  script wrote. When a number changes, update `docs/RESULTS.md` and the model card in the
  same PR, and name the file.
- **Report intervals.** Use 95% bootstrap intervals over the unit that was sampled (pages
  or documents), as the existing scripts do.
- **Say what is simulated.** All Serbian shreds so far are simulated. Never present a
  simulated result as a real-shred result.
- **Red ink stays red** (Model 2): ink a model infers is never blended into the scan.

## Data and weights

- **No generated data in git.** Data sets are release assets (`tools/fetch_data.py`). A new
  data set needs a `DATA.md` entry with the command and seed that rebuild it.
- **Weights under 25 MB** go in `models/`, with a `TRAINING.md` entry: command, data,
  seed, steps. Larger weights become release assets.
- **Verifying weights.** Every file under `models/` is listed in `models/SHA256SUMS`, and
  every loader goes through `strip.weights`, which refuses a file whose SHA-256 does not
  match its line or that is not listed. Torch checkpoints load with `weights_only=True`;
  joblib files are pickles and cannot be loaded safely, so the checksum is their only
  protection. After adding or retraining weights, run
  `uv run python tools/weights_sums.py --write` and commit `SHA256SUMS` with them; CI runs
  the check (`uv run python tools/weights_sums.py`, or `shasum -a 256 -c models/SHA256SUMS`).
  To load your own checkpoint from `runs/` during development, set
  `STRIP_ALLOW_UNVERIFIED_WEIGHTS=1`. Never set it for casework.
- **No third-party data** (S-MARQUES, S-ISRI-OCR, S-CDIP, RVL-CDIP, D1–D3): instructions only.
- **No secrets.** API keys live in `.env`, which is git-ignored. Never print or commit them.
- **Hosted APIs.** No page images or document text go to a hosted model without the
  owner's approval. Local models are the default.

## Running heavy jobs

The project runs on one laptop. Run long training or pile jobs one at a time through
`tools/run_pool.py` (it keeps CPU and memory under a cap). Two heavy jobs in parallel have
crashed the machine before. For MPS jobs, set
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`.

## Style

- Python 3.12, managed with `uv`. Match the style of the file you edit.
- Scripts run from the repo root and resolve paths from it
  (`Path(__file__).resolve().parents[2]`).
- Docstring at the top of each script: what it does, and a `usage:` line.

## AI-assisted contributions

AI assistants are welcome; say in the PR when code or text was AI-generated, and check it
as you would anyone's work. See `AI_USE.md`.
