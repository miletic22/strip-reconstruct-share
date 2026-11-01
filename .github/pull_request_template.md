## What and why

<!-- One or two sentences. Link the issue if there is one. -->

## Model

- [ ] Model 1 (reassembly)   - [ ] Model 2 (readable page)   - [ ] shared / tooling

## Checks

- [ ] `uv run pytest` passes
- [ ] Ran the changed scripts from the repo root (say which, and on what data)
- [ ] If a reported number changed: updated `docs/RESULTS.md` and the model's `MODEL_CARD.md`, with the result file it comes from
- [ ] No frozen test set was used for tuning (dev sets only; see `docs/evaluation_protocol.md`)
- [ ] No secrets (`.env`), no generated data, no third-party data in the diff
- [ ] Heavy jobs ran one at a time (`tools/run_pool.py`)
- [ ] AI-generated changes are marked as such in the description (see `AI_USE.md`)
