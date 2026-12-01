# Contributing

Thanks for your interest in EvoVisualHarness.

## Before opening a pull request

```bash
pip install -e ".[dev]"
pytest scripts/tests                     # contract tests: the runtime audit and a full evolve round with scripted models, no API
EVH_SLOW_TESTS=1 pytest scripts/tests    # also the FrameStream and GlyphStream rounds (minutes each)
```

The suite runs on a fresh clone without any dataset or key: the question-answering checks use a synthetic family built on
the fly (`inner.tasks.custom`), FrameStream and GlyphStream are generated, and the BabyVision tests skip until
`scripts/setup/setup_dataset.py --babyvision` has fetched the pinned checkouts.

## What is welcome

- **New task families**: a family built from a description and examples (`evovisualharness.Task.from_examples`), or a
  module under `src/inner/tasks/` with `split()`, `seeds_for()`, `task_id_of()` and a task class, registered in
  `src/inner/tasks/registry.py`. External code or data goes in `config/dataset/sources.json`, pinned to a commit.
- **Harness components** the proposer can use (runtime hooks, context APIs under `src/inner/runtime/`) and proposer-side
  improvements under `src/outer/` (selection, gates, the library). Extend `scripts/tests/runtime_audit.py` with a check
  for every new kind of part: what it delivers must be verified to reach the model.
- **Visual operations** for the taxonomy (`config/visual_taxonomy.json`), with their source.

## Conventions

- No site paths, account names or credentials in the tree (`scripts/tests/test_layout.py` checks it). Keys live in a
  0600 file outside the repository, named by `EVH_API_KEY_FILE`.
- Text that the proposer reads (task notes, the API reference in `src/outer/harness/system.md`) states facts - what the
  harness receives, what the executor receives, the limits - never a way to solve a task.
- The runtime never transforms harness data silently: a limit either holds the data whole or says so in its output.
- Keep incident narratives out of the code; a short neutral comment is enough.
