# Contributing

These rules hold for every stage of the project. CI enforces the mechanical
ones; the reviewer of each pull request enforces the rest.

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Run `uv sync --extra cu130 --extra demo` on a machine with an NVIDIA GPU,
   or `uv sync --extra cpu --extra demo` anywhere else. It creates `.venv` with
   Python 3.12, the matching PyTorch build, Gradio for the demo and the exact
   versions pinned in `uv.lock`.
3. Run `uv run pre-commit install`, so every commit is formatted and linted.

| Task | Command |
|---|---|
| Format and lint | `uv run ruff format` then `uv run ruff check --fix` |
| Type check | `uv run mypy` |
| Tests with coverage | `uv run pytest --cov` |
| Add a dependency | `uv add <package>` (`uv add --dev <package>` for tools), then commit `uv.lock` |

## Workflow

- `main` always passes CI. Work on one branch per stage or feature
  (`e1-corpora`, `e5-recorder`) and merge it through a pull request.
- A teammate reviews every pull request, CI must be green on Linux and
  Windows, and we squash-merge. Pull requests are our record of who did what
  for the final README.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):
  `feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`.

## Code standards

### Structure

- All logic lives in the `voice_emotion` package. The command line, notebooks
  and the Gradio demo only call it.
- Imports follow the layers in [docs/architecture.md](docs/architecture.md):
  a module never imports from a layer below it in that table.
- One module per stage of the pipeline, not one per class: a reader finds a
  whole stage in one file. Keep a module under about 400 lines (1,000 is a hard
  stop) and a function under about 40; split before you get there.
- Keep computation pure: functions take arrays or typed records and return new
  ones. File access, downloads and training loops stay in thin orchestration
  code at the edges.
- Prefer a lookup table or a small typed model over a chain of `if`
  statements, and delete code instead of commenting it out.

### Types and contracts

- Annotate everything; mypy runs in strict mode. Avoid `Any`, `cast` and
  optional values that paper over an unclear rule.
- Every tunable value comes from `configs/*.yaml`, validated by
  `voice_emotion.config`. No defaults hidden in code and no magic numbers.
- Whatever crosses a stage (config, clip table, speaker folds, model inputs and
  outputs, exported files) is a contract listed in the architecture document,
  with a test that guards it.
- Fail loudly: raise with a message that says what is wrong instead of
  silently falling back to something else.

### Data and reproducibility

- Never commit corpora, caches, checkpoints or model files. `data/` and
  `runs/` are ignored, and a hook blocks files over 1 MB.
- No speaker ever appears in two splits, and a test proves it.
- Every run writes its resolved config, seed, git commit and metrics next to
  its outputs, so any number in the README can be traced back to a run.

### Tests

- New behaviour comes with tests. CI uses small synthetic inputs and never
  downloads a corpus.
- A test name states the behaviour it checks, and an expected error is matched
  by its message, so a test cannot pass for the wrong reason.
- Coverage stays at or above 85 %.

### Notebooks

- Notebooks are thin drivers, for example to train on Colab: they install the
  package and call it. Outputs are stripped on commit.

## Definition of done

A pull request is ready to merge when:

- CI is green on Linux and Windows;
- new behaviour is tested;
- any contract it changes is updated in `docs/architecture.md`;
- a teammate has reviewed it with the questions below.

## Review questions

- Is there a simpler structure that makes some branches, helpers or layers
  unnecessary?
- Does each piece of logic live in the layer that owns the concept?
- Did a module or function grow past a healthy size, or gain special cases in
  an unrelated flow?
- Are types and contracts explicit, or do casts, optional values and silent
  fallbacks hide them?
- Does it duplicate something an existing helper already does?
