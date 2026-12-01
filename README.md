<p align="center">
  <img src="assets/evovisualharness_logo.svg" alt="EvoVisualHarness" width="520">
</p>

<p align="center">
  <!-- TODO(authors): Website / Paper / Hugging Face / Artifacts links once the paper is public -->
  <a href="#quick-start"><strong>Quick Start</strong></a> &ensp;|&ensp;
  <a href="#how-it-works"><strong>How It Works</strong></a> &ensp;|&ensp;
  <a href="#tasks"><strong>Tasks</strong></a> &ensp;|&ensp;
  <a href="https://github.com/SaFo-Lab/HarnessTTT"><strong>HarnessTTT</strong></a>
</p>

<p align="center">
  <!-- TODO(authors): arXiv and Hugging Face badges once the paper is public -->
  <a href="https://github.com/gray311/EvoVisualHarness"><img src="https://img.shields.io/github/stars/gray311/EvoVisualHarness?style=flat&logo=github&color=181717" alt="GitHub stars"></a>
  <a href="https://github.com/SaFo-Lab/HarnessTTT"><img src="https://img.shields.io/badge/package%20format-HarnessTTT-0F8B8D?style=flat" alt="Package format: HarnessTTT"></a>
  <!-- TODO(authors): add the license badge once LICENSE is chosen -->
</p>

<p align="center">
  <strong>Evolve how a frozen model looks — EvoVisualHarness evolves a task-specific visual harness around a frozen multimodal model, and keeps only the visual parts the model relies on.</strong>
</p>

---

## What is EvoVisualHarness?

A multimodal agent is a frozen **executor** model plus a **harness**: the prompt, tools, skills, memory and control flow that decide what it sees and does at each step. On visual tasks the harness decides how the agent looks — which views it can produce, when it produces them, and which it keeps. **EvoVisualHarness** evolves a **visual harness** for one task family: **visual tools** whose inputs and outputs carry images, together with the **visual skills**, **visual memory** and **visual workflow** that decide when and how the agent looks. The executor is never touched.

A proposer model composes candidates from a visual operation taxonomy and a library of earlier harnesses; the frozen executor runs each candidate; a gate keeps a candidate only if it beats the incumbent on paired questions and — if it shows the agent images — only if its score falls when those images are taken away. What comes out is a readable harness package in [HarnessTTT](https://github.com/SaFo-Lab/HarnessTTT)'s format and a **visual harness library** of every accepted harness and tool, with the evidence that admitted it.

<p align="center">
  <img src="assets/overview.png" alt="Overview of EvoVisualHarness" width="100%">
</p>

*Figure 1. Left: the visual operation taxonomy, 42 operations in eight families, from which the proposer composes visual tools. Centre: task-specific evolution for one task family; a gate accepts a candidate harness h only if it beats the incumbent and, when it produces images, only if those images are relied on. Right: the visual harness library stores accepted tools, skills and harnesses, is retrieved for the next family, and can be loaded into other agents.*

### Key Results

| | |
|---|---|
| **6.0× / 3.5×** | On EngiBench Photonics2D and Thermoelastic2D, the evolved harnesses score 6.0 and 3.5 times higher than VISTA, a hand-designed visual harness whose views go unused or lower its score outside its home domain (draft, Introduction) |
| **65.3% vs 64.0%** | On BabyVision visual tracking, starting from a harness with no tools and without access to VISTA's design, evolution reaches VISTA's accuracy on the 25 held-out questions (draft, Abstract) |
| **−10.7 points** | Blanking that harness's images costs 10.7 of its 17.3-point gain over the tool-less seed: most of the gain comes from the views it learned to produce (draft, Introduction) |

Numbers from the current draft; they will be updated from the paper's final tables.

---

## Installation

```bash
git clone https://github.com/gray311/EvoVisualHarness.git && cd EvoVisualHarness
pip install -e .                                       # packages: evovisualharness, inner, outer (+ src/pipeline.py)
cp config/local.env.example config/local.env           # endpoint, model names, the key FILE (one key per line), Slurm account
python3 scripts/setup/setup_dataset.py --babyvision    # BabyVision + the VISTA baselines only: pinned VISTA and BabyVision
python3 scripts/setup/setup_dataset.py --discovery     # cp26 / heilbronn11 seeds only; pip install -e ".[discovery]" for EngiBench
bash scripts/setup/preflight.sh                        # imports, the runtime audit (no API), one call to each model
```

Any OpenAI-compatible chat-completions endpoint runs the loop: `EVH_API_BASE`, the model names `EVH_EXECUTOR` and `EVH_PROPOSER` (and `EVH_JUDGE` for judged answers) go in `config/local.env`, and `EVH_API_KEY_FILE` names a file (mode 0600, outside the repository) that holds the key; a key never travels on a command line or into a log. Several keys, one per line, form a **key pool**: calls rotate over them, so parallel rollouts add up the endpoint's per-key rate limits, and a refused or exhausted key is set aside while the run goes on. The paper uses DeepSeek-v4.1-flash as the frozen executor and GPT-5.6 or Claude Opus 5.5 as the proposer. Python ≥ 3.10; FrameStream, GlyphStream and your own task families need no download ([`dataset/README.md`](dataset/README.md)). Operations guide for the full loop: [`docs/pipeline_guide.md`](docs/pipeline_guide.md).

---

## Quick Start

### Optimize a visual harness for your own task

The user gives a task (a description and a train batch of images with questions and answers), the initial harness, and the models; EvoVisualHarness returns the evolved visual harness package and the visual harness library.

```python
import evovisualharness as evh

# A train batch: one image (or a frame stream) per question, with its reference answer and an optional type
train_batch = [
    {"image": "data/maze_001.png", "question": "Which entrance reaches the exit? (A) top (B) left (C) right",
     "answer": "B", "type": "maze"},
    {"image": "data/lines_001.png", "question": "Which letter is the number 3 connected to?",
     "answer": "D", "type": "connect"},
    # ...
]

if __name__ == "__main__":                              # rollouts run in spawned processes, which import this script
    task = evh.Task.from_examples(
        "my-visual-task",
        "Each question shows a diagram of paths; answer by following them.",   # facts about the task, for the proposer
        train_batch,
        answer="exact",                                 # or "judge": the judge model (EVH_JUDGE) grades free-form answers
    )
    result = evh.optimize(
        task=task,
        seed_harness=evh.INITIAL_HARNESS,              # path to the initial harness (src/inner/harness): a prompt, no tools
        executor_lm="<executor-model>",                # frozen: never updated (default EVH_EXECUTOR)
        proposer_lm="<proposer-model>",                # writes the candidates (default EVH_PROPOSER)
        rounds=3,
        proposals_per_round=4,
    )

    print("Evolved harness:", result.best_harness_path)      # agent.yaml, system.md, tools/, custom_tools/, middlewares/ ...
    print("Visual harness library:", result.library_path)   # index.json + every accepted harness, with its evidence
```

**Result:** On BabyVision visual tracking, starting from this initial harness, the evolved harness reaches 65.3% on the 25 held-out questions against VISTA's 64.0%, and loses 10.7 points when its images are blanked. These are the draft's numbers, not the output of this snippet.

The same run as a script: `python examples/quickstart_custom_task.py --examples my_task.jsonl --name my-task --rounds 1 --proposals 2` (`--dry-run` only resolves the configuration). The train batch is split, stratified by `"type"`, into the questions the proposer studies (feedback) and the questions acceptance is decided on (gate), which the proposer never sees one by one; examples passed as `test_batch=` stay out of the loop.

**Hardware:** the loop needs CPUs and an endpoint, not GPUs: every model call goes to the endpoint, and every rollout runs in its own process (`parallel` at a time; a 24-core node runs 12–48). Long runs go through Slurm with `scripts/pipeline/job.sh`, which runs on a snapshot of `src/` so the tree can be edited while a run goes. `optimize()` is the configuration-file entry point `python3 src/pipeline.py <config.yaml>` in Python form, and it writes the same run directory (`runs/<campaign>/<name>/`); a killed call resumes from the last completed round.

What you get back is a directory. A package accepted in one round on a 12-question frame-stream task (DeepSeek-v4.1-flash executor, GPT-5.6 proposer) looks like this:

```text
r1_0_deterministic_stream_tracker/
├── agent.yaml                         # the harness spec after materialization
├── system.md                          # evolved executor system prompt
├── middlewares/track_and_solve_stream.py   # generated hooks: on_frame keeps every frame's measurements, on_start answers
├── tools/                             # tool schemas (none here; generated tools add custom_tools/*.py)
├── spec.json                          # the proposer's artifact, to build on
├── STRUCTURE.md                       # a readable card: every part and the workflow it implements
├── evaluation.json                    # its rollouts, its evidence twin's rollouts, and the gate's verdict
└── targeted.json                      # the gate on the questions where its parts acted
```

An excerpt of that package's `agent.yaml` (the proposer's addition, verbatim):

```yaml
middlewares:
- import: inner.runtime.gen_middleware:GeneratedMiddleware
  params:
    py_path: ./middlewares/track_and_solve_stream.py
    name: track_and_solve_stream
  description: Records colour-mask centroids and bounds for every streamed frame, then computes the answer
    and an auditable trace for the six supported temporal question types.
```

### Run an evolved harness on a different executor

A package is a file tree, so it runs with any executor the endpoint serves, with no further evolution. Measure it on held-out questions next to its evidence twin:

```python
import evovisualharness as evh

if __name__ == "__main__":
    task = evh.load_task("custom:runs/tasks/my-visual-task")       # or evh.examples.babyvision.init_task()
    for blank in (False, True):
        row = evh.run_harness(
            "runs/evh/my-visual-task/r2_1_<candidate>",            # the evolved package (dir with agent.yaml)
            task,
            split="test",                                          # the held-out examples
            blank_visual=blank,                                    # True: its evidence twin
            executor_lm="<another-model>",
        )
        print("evidence twin" if blank else "held-out", row["mean"])
```

`run_harness` runs one rollout per question and pass in its own process and returns the summary with every rollout record (calls, hook events, memory operations, images delivered, the transcript); `python -m inner.cli.run_harness --harness <pkg> --task <task> --split <split> [--blank-visual] --tag <name>` does the same from the shell. With `blank_visual=True` every view the harness produces comes from another question of the same type (`twin_mode: swap`, the default; `black` blanks them instead), while the executor still sees the true question: a harness whose score does not fall under its twin is not using its views. Rollouts that failed on transport are kept but marked `crashed`, and never scored.

### Bring your own task

Tasks are registered by files. `Task.from_examples` writes a task family as a directory - `task.json` (name, description, `answer`: `exact` or `judge`, optional memory caps) and `examples.jsonl` (one question per line) with its images - and registers it as `custom:<dir>`, so that every rollout process can read it:

```json
{"image": "images/q0000.png", "question": "Which entrance reaches the exit? (A) top (B) left (C) right", "answer": "B", "type": "maze"}
{"frames": ["images/q0001_f00.png", "images/q0001_f01.png"], "question": "In which frame ...?", "answer": "2", "type": "stream"}
{"image": "images/q0002.png", "question": "...", "answer": "C", "type": "maze", "split": "test"}
```

A `frames` example is a frame stream: the frames reach the harness one at a time through the `on_frame` hook, with no model call, and the executor sees only the last one. The description is shown to the proposer and states facts - what the harness receives, what the executor receives, the limits - never a way to solve the task. A family whose questions are generated (FrameStream) or come from a benchmark loader (BabyVision) is a module under `src/inner/tasks/` with `split()`, `seeds_for()`, `task_id_of()` and a task class, registered in `src/inner/tasks/registry.py`:

```bash
python3 src/pipeline.py config/pipelines/framestream.yaml --dry-run    # the resolved configuration of a built-in family
python3 src/pipeline.py config/pipelines/framestream.yaml              # one run; --name run_b for an independent second run
```

---

## How It Works

Each round turns the incumbent's rollouts into at most one accepted change:

1. **Plan** — the proposer brainstorms the dimensions it would explore and ranks them; the round takes the top ones, then picks the rest by maximal marginal relevance against everything archived, keeping slots for ideas built on other archived parents.
2. **Propose** — each dimension becomes one candidate harness, written as a patch over a parent. The proposer reads the incumbent's trajectories and verdicts, example questions with the executor's answers (never the references), refused candidates with their reasons, the library, and the visual operation taxonomy.
3. **Gate the code** — generated code passes a static gate and a sandboxed self-test before it can run; a code audit refuses any candidate whose code emits a conclusion that does not depend on the image.
4. **Roll out & gate the score** — every survivor runs on the gate questions beside a fresh measurement of the incumbent. It **helps** if it wins on paired questions (one-sided sign test, α = 0.125); if it shows images, it is **relied on** only if it also beats its evidence twin (β = 0.25). A part is judged on the questions where it acted and may not cost more than two questions elsewhere.
5. **Accept & keep** — the best accepted candidate becomes the incumbent and enters the visual harness library; the round's two best candidates are also combined into one more candidate (crossover).

A **visual harness** is the object of search (paper, Eq. 1):

| Component | Kind | What it controls | In a package |
|---|---|---|---|
| Visual tools *T_v* | visual | views computed from the image or state | `custom_tools/*.py`, `tools/*.tool.yaml`; executor-invoked, or auto-run before the first turn |
| Visual skills *K_v* | visual | when to look and how to read a view | `skills/*/SKILL.md` |
| Visual memory *R_v* | visual | which views stay in context; what is kept across turns and frames | `keep_images`, `ctx.memory_*`, `before_model` hooks |
| Visual workflow *W_v* | visual | views produced without a request | `auto_tool`, `on_start`, `after_tool`, `on_frame` hooks |
| Prompt *p* | general | task instructions | `system.md` |
| Hooks *k* | general | actions at fixed points of the loop | `middlewares/*.py`, `turn_reminder` |
| Budget *b* | general | model calls per question, shared by executor turns and sub-agents | `max_iterations` |

Generated tools and hooks are plain Python with one entry point (`run(ctx, args)`, or a named hook); `ctx` exposes the observation, pixels, crops, drawing, `show()`, visual memory, sub-agents and the frame index, and nothing else (no file, network or subprocess access). The **visual operation taxonomy** (`config/visual_taxonomy.json`) gives the proposer 42 operations in eight families — select 8, perceive 8, annotate 9, readout 7, transform 1, synthesize 5, symbolic 2, logic 2 — with 13 task-property priors, 8 design principles and 26 entries of negative evidence, as prior knowledge, not a checklist. The **visual harness library** (`runs/<campaign>/library/`: `index.json` and every accepted package) records, for each accepted harness, the evidence that admitted it, and each generated tool its accepted harness actually called, with its code; the proposer of a new family reads other families' entries first. Code map: proposer side `src/outer/` (proposing, genome and compiling, reviewer, reward, rounds, library), executor side `src/inner/` (runtime, task families, initial harnesses, VISTA baselines), loop `src/pipeline.py`, API `src/evovisualharness/`.

---

## Tasks

| Task family | Registry name | Input | Metric | In this release |
|---|---|---|---|---|
| BabyVision visual tracking (VISTA's 39: 14 selection / 25 held-out) | `babyvision` | one image, one question | accuracy (official judge) | yes (`setup_dataset.py --babyvision`) |
| FrameStream | `framestream` | 8-frame stream; the executor sees the last frame | accuracy (exact) | yes (synthetic) |
| GlyphStream | `glyphstream` | 8-frame stream of letters; image memory ≤ one frame of pixels | accuracy (exact) | yes (synthetic) |
| Your own family | `custom:<dir>` | images or frame streams with questions | exact match or judge | yes (`Task.from_examples`) |
| Circle packing, n=26 | `cp26` | discovery: program → packing | sum of radii | yes (`--discovery`) |
| Heilbronn triangles, n=11 | `heilbronn11` | discovery: program → points | smallest triangle area | yes (`--discovery`) |
| EngiBench Beams2D / Photonics2D / Thermoelastic2D | `beams2d`, `photonics2d`, `thermoelastic2d` | discovery: program → design | problem objective | yes (`.[discovery]`) |
| ARC-AGI-3, OfficeQA, and the discovery tasks of Figures 2–3 | — | — | — | not yet |

"In this release" means the family runs from this tree once its sources are set up: BabyVision through VISTA's pinned copy of the benchmark, the circle-packing and Heilbronn seeds from SkyDiscover, both pinned in `config/dataset/sources.json`; FrameStream, GlyphStream and custom families are self-contained.

<p align="center">
  <img src="assets/tasks.png" alt="The eight discovery tasks of the paper" width="100%">
</p>

*Figure 3 (paper). The eight discovery tasks of the paper: what a view of a candidate looks like on each. No benchmark supplies an image; the harness must render such a view for itself.*

<p align="center">
  <img src="assets/discovery.png" alt="Score after each evolution round on the discovery tasks" width="100%">
</p>

*Figure 2 (paper). Score after each evolution round, round 0 being the seed harness shared by every method; a flat segment is a round in which no candidate was accepted. The curves are placeholders in the current draft.*

---

## Released Harnesses

Evolved packages will be released with the paper (TODO(authors): location). Every package is a complete harness in HarnessTTT's format:

```text
<package>/
├── agent.yaml          # agent configuration and component bindings
├── system.md           # evolved executor system prompt
├── spec.json           # the proposer's artifact before materialization
├── STRUCTURE.md        # every part and the workflow it implements
├── skills/*/SKILL.md   # loadable visual skills
├── custom_tools/*.py   # generated visual tools (capability-limited)
├── tools/*.tool.yaml   # tool schemas
├── middlewares/*.py    # generated hooks (on_start, after_tool, before_answer, before_model, on_frame)
└── subagents/*.md      # sub-agents the harness consults
```

Run one with `evh.run_harness(package_dir, task, ...)` (or `python -m inner.cli.run_harness --harness <package_dir>`). Use the whole directory: prompt, tools, hooks, sub-agents and control parameters define the artifact together.

---

## When EvoVisualHarness Shines

- **Frozen or API-only multimodal models** — nothing is fine-tuned; what is learned is a file tree the model runs with.
- **Visual tasks where looking again pays** — mazes, diagrams, designs, frame streams: tasks where the decisive information is in an image and a better view changes the answer.
- **Tasks with no image to answer about** — discovery and design tasks, where every view must be rendered from the state by the harness itself.
- **Small train batches** — a few questions per type are enough for the paired gate to refuse what does not help.
- **Auditable artifacts** — every accepted change is a named file, accepted with its evidence, including whether its images were used.

---

## Release Scope

**Included:** the evolve loop (`src/pipeline.py`, `src/outer/rounds/`) with its proposer (`src/outer/proposing/`, prompts in `src/outer/harness/`); the visual operation taxonomy (`config/visual_taxonomy.json`); the spec and compiler (`src/outer/genome/`, `src/outer/compiling/`); validation and the code audit (`src/outer/reviewer/`, `src/outer/rounds/evolve.py`); the gate and the evidence twin (`src/outer/reward/`); the visual harness library (`src/outer/library/`); the executor runtimes for question answering and discovery with their sandbox for generated code and the key pool (`src/inner/runtime/`); the task families above; the initial harnesses and the VISTA baselines (`src/inner/harness*`, `src/inner/baselines/`); contract tests that run the whole loop with scripted models and a scripted local endpoint, no API (`pytest scripts/tests`); the Slurm wrapper (`scripts/pipeline/job.sh`) and the harness inspector (`scripts/tools/inspect_harness.py`); pinned external sources (`config/dataset/sources.json`, `config/dependencies.lock.json`).

**Not included:** the external checkouts (VISTA, BabyVision, SkyDiscover, fetched at pinned commits by `scripts/setup/setup_dataset.py`), model endpoints and keys, run directories, and evolved packages (released with the paper instead). The ARC-AGI-3 and OfficeQA families, the baselines other than VISTA, and the discovery tasks of Figures 2–3 are not in this release yet.

---

## Further Reading

- **Operations guide:** [`docs/pipeline_guide.md`](docs/pipeline_guide.md), [`scripts/pipeline/README.md`](scripts/pipeline/README.md), [`src/inner/README.md`](src/inner/README.md), [`src/outer/README.md`](src/outer/README.md), [`dataset/README.md`](dataset/README.md)
- **Package format:** [HarnessTTT](https://github.com/SaFo-Lab/HarnessTTT)
- **Paper:** EvoVisualHarness: Evolving Task-Specific Visual Harnesses for Multimodal Agents (TODO(authors): link)

---

## Contributing

New task families (`evh.Task.from_examples`, or a module registered in `src/inner/tasks/registry.py`), runtime capabilities and proposer-side improvements are welcome; see [`CONTRIBUTING.md`](CONTRIBUTING.md). Run `pytest scripts/tests` before opening a pull request.

---

## Citation

```bibtex
@misc{evovisualharness2026,
  title  = {EvoVisualHarness: Evolving Task-Specific Visual Harnesses for Multimodal Agents},
  author = {{EvoVisualHarness authors}},
  year   = {2026},
  note   = {TODO(authors): authors and arXiv identifier},
  url    = {https://github.com/gray311/EvoVisualHarness}
}
```
