# src/inner — the executor side (frozen executor + visual harness → answer + score)

**Inner loop:** `M + h → answer + score`. A frozen executor **M** runs one task instance inside a harness **h**; the
score of that rollout is what the outer loop (`src/outer`) compares. A harness is a package in HarnessTTT's format, the
same surface the proposer writes; this package loads it, runs it against an OpenAI-compatible endpoint, and records
everything the harness did.

## The harness packages

```text
harness/                  # the initial visual harness for question-answering families: a system prompt, no tools
harness_discovery/        # the initial harness for discovery tasks: edit_solution / evaluate_solution / finish + one skill
baselines/vista_qa/       # VISTA on question answering: its inspect and read_pixels tools, VISTA's own handlers
baselines/vista_discovery/# VISTA ported to discovery: view_solution + inspect + read_pixels with VISTA's caps
```

Every package is `agent.yaml` (the mount graph: tools with their bindings, skills, middlewares, sub-agents,
`max_iterations`, `keep_images`), `system.md`, `tools/*.tool.yaml`, and - in evolved packages - `custom_tools/*.py`,
`middlewares/*.py`, `skills/*/SKILL.md`, `subagents/*.md` and `spec.json`.

## What a question-answering rollout does

1. The question image (or, for a frame-stream family, the last frame) and the question open the conversation, with a
   contract listing the harness's tools, skills, sub-agents and the model-call budget.
2. Frame-stream families first pass every frame to the `on_frame` hooks, with no model call; what the harness keeps
   (visual memory, notes) is all that survives of frames 1..n-1.
3. Auto-run tools and `on_start` hooks run before the first turn; their text and images join the context.
4. Each executor turn may call tools (built-in, generated, `LoadSkill`, `ask_subagent`); `after_tool` hooks see each
   result; `before_model` hooks curate the context (drop, pin, note, recall from memory) before every model call.
5. A reply without a tool call is the answer (`\boxed{}`); `before_answer` hooks may challenge it (at most twice). On
   the last allowed call the tools are withdrawn. Every executor turn and sub-agent call spends one of the question's
   model calls.
6. The answer is scored by the family (exact match; BabyVision's official judge; a custom family's judge).

The **evidence twin** (`blank_visual=True`) reruns the same harness with every view it produces taken from another
question of the same type (`EVH_TWIN_MODE=swap`) or blanked (`black`); the executor still sees the true question.

## Modules

| File | Role |
|---|---|
| `runtime/qa.py` | `run_qa`: the question-answering loop above; `QASession` (budget, memory, frames, shown images) and `QAToolContext` (what generated code sees: observation, pixels, crops, drawing, `show`, visual memory, sub-agents, frame index); `ContextView` for `before_model` hooks |
| `runtime/runner.py` | `load_harness` (package → bound tools, skills, middlewares, sub-agents) and `run`, the discovery edit → evaluate loop; image transport and `keep_images` eviction |
| `runtime/context.py` | the discovery `ToolContext` (state, default render, canvas, `show`) and the shared image helpers |
| `runtime/custom_tool.py` | the sandbox for generated code: static gate (whitelisted imports, no I/O builtins, no dunder access), time limits, `run(ctx, args)` dispatch |
| `runtime/gen_middleware.py` | generated middleware: the five hooks, each in its own cancellable thread with a compute-time limit |
| `runtime/middleware.py` | built-in middlewares: `auto_tool`, `turn_reminder`, `budget_reminder`, `auto_view` |
| `runtime/llm.py` | the chat-completions client: endpoint, models and key from the environment; retries, in-flight cap, `LLMError` |
| `runtime/pool.py` | rollouts in parallel processes, one fresh process per rollout |
| `tasks/registry.py` | the question-answering families by name (`babyvision`, `framestream`, `glyphstream`, `custom:<dir>`) |
| `tasks/custom.py` | a family from a task description and examples (`write_family`, `Family`, `CustomTask`, `CustomStreamTask`) |
| `tasks/babyvision.py` | BabyVision through VISTA's pinned loader: splits (`paper_*`, `selection/heldout`, `full_*`, `dev_*`), official judge |
| `tasks/framestream.py`, `tasks/glyphstream.py` | the synthetic frame-stream families (coloured shapes; same-colour rotated letters with a pixel-capped memory) |
| `tasks/discovery.py`, `tasks/discovery_problems.py` | discovery tasks: description, seed program, verifier, default renderer; candidate programs run in `evaluation/child.py` under a CPU limit |
| `tools/discovery.py`, `tools/visual.py`, `tools/vista_bv.py` | built-in tool bindings: the discovery interface; VISTA's tools ported to discovery; VISTA's own tools on BabyVision |
| `cli/run_harness.py` | `python -m inner.cli.run_harness`: one harness on a split, every rollout to JSON |

## Running

```bash
source config/env.sh
python -m inner.cli.run_harness --harness src/inner/harness --task framestream --split fs_test --tag seed_fs
python -m inner.cli.run_harness --harness src/inner/harness --task framestream --split fs_test --blank-visual --tag seed_fs_twin
python3 scripts/tests/runtime_audit.py      # every kind of part reaches the model where it should (scripted model, no API)
```
