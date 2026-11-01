# Use of AI in this repository

Much of this repository was written with an AI assistant, Claude (Anthropic), working
under the direction of Goran Miletić. This file says what that means, so a reader knows
what to trust and what to check.

## What the AI did

- Wrote most of the code in `src/`, `model1_reassembly/` and `model2_readable_page/`.
- Ran the experiments and wrote the result files they produced.
- Drafted the documentation, the reports in `docs/` and `model*/docs/`, and the paper drafts.

Two separate AI sessions did this work:
- one for Model 1 (strip reassembly);
- one for Model 2 (readable page).

## What a person did

Goran Miletić:
- set the goals and chose the data;
- decided what to build next, and approved anything sent to an outside service;
- read the results and reports and decided what is released.

<!-- Goran: please check the line below says exactly what you reviewed, and edit it. -->
He has reviewed the headline results and the documents shared outside. He has not
reviewed every line of code.

## How the work was checked

- **Numbers come from scripts, not from writing.** Every reported number is produced by a
  script in this repository from data that is either in the repository or rebuildable
  from it (see each model's `DATA.md`). [`docs/RESULTS.md`](docs/RESULTS.md) lists each
  headline number with the file it comes from.
- **Settings were committed before each test run.**
  - Model 2's frozen test was run once.
  - Model 1's large test piles were rerun after each new committed freeze: the sideways pile
    four times, the normal pile twice. Later runs on the same pile are therefore less
    independent. Each run is documented in `model1_reassembly/docs/*_frozen*.md` and
    `*_results.md`.
  - Model 1's single-page results use public benchmarks (D1–D3) that also served in
    choosing the review rule, as the paper says.
- **Cross-review between the two sessions.** The Model 1 session reviewed Model 2's code,
  documents and numbers, and the Model 2 session reviewed Model 1's. Findings and fixes
  are listed in [`docs/REVIEW.md`](docs/REVIEW.md). Both sessions are the same AI model,
  so this review is not independent of the AI that wrote the work: it catches slips, not
  shared blind spots. A human or an independent reviewer is still needed.
- **Unit tests** (`uv run pytest`, 54 tests) cover parts of the library in `src/strip/`;
  they do not cover the deep models, `scale` or `feed_net`. Experiment scripts
  are checked by re-running them, not by unit tests.

## What this means for you

- Treat the code like any unreviewed contribution: read it before relying on it.
- If a number in a document does not match what its script prints, the script wins.
  Please open an issue.
- All Serbian shreds are simulated. No result here has been checked on real shredded
  Serbian paper yet.
- Results with intervals cover only the sampling of pages or documents, not how faithful
  the simulator is to real shredders.
