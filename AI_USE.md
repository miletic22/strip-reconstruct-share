# Use of AI tools

Goran Miletić designed this project and is responsible for it. Goran:
- set the research questions and chose the data;
- made the architectural decisions;
- directed the training;
- directed and checked the evaluation runs;
- reviewed every line of code, every document and every reported number;
- decided what is released.

An AI coding assistant, Claude (Anthropic), was used as a tool during development:
- to propose technical components, which Goran chose among and approved before use;
- to write and refactor code to the author's specification;
- to execute training and evaluation runs on the author's machine at the author's instruction;
- to draft documentation, which the author then edited.

## How results were checked

- **Every reported number comes from a script.** The scripts are in this repository and
  read data that is in it or can be rebuilt from it. [`docs/RESULTS.md`](docs/RESULTS.md)
  lists each headline number with its source file.
- **Settings were committed before each test run.**
  - Model 2's frozen test was run once.
  - Model 1's large test piles were rerun after each new committed freeze, so later runs on
    the same pile are less independent. Each run is documented in
    `model1_reassembly/docs/`.
- **Each model was cross-checked** against its result files before release
  ([`docs/REVIEW.md`](docs/REVIEW.md)).
- **Unit tests** (`uv run pytest`) cover parts of `src/strip/`. Experiment scripts are
  checked by re-running them.

## Limits to keep in mind

- All Serbian shreds are simulated. No result has yet been checked on real shredded
  Serbian paper.
- The 95% intervals cover the sampling of pages or documents only. They do not cover how
  faithfully the simulator imitates a real shredder.
- If a number in a document does not match what its script prints, the script wins. Please
  open an issue.
