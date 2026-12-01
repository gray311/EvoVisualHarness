<p align="center">
  <img src="assets/evovisualharness_logo.svg" alt="EvoVisualHarness" width="520">
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick Start</strong></a> &ensp;|&ensp;
  <a href="#how-it-works"><strong>How It Works</strong></a> &ensp;|&ensp;
  <a href="#tasks"><strong>Tasks</strong></a> &ensp;|&ensp;
  <a href="#visual-harness-library"><strong>Library</strong></a> &ensp;|&ensp;
  <a href="https://github.com/SaFo-Lab/HarnessTTT"><strong>HarnessTTT</strong></a>
  <!-- TODO(authors): add Website / Paper / Hugging Face links and badges once the paper is public -->
</p>

<p align="center">
  <!-- TODO(authors): arXiv, Hugging Face paper and artifacts badges; the license badge once LICENSE is chosen -->
</p>

<p align="center">
  <strong>Evolve how a frozen model looks — EvoVisualHarness writes a task-specific visual harness around a frozen multimodal model, and keeps only the visual parts the model actually relies on.</strong>
</p>

---

## What is EvoVisualHarness?

Multimodal agents increasingly reason by acting on images: they crop, annotate, render and revisit what they see. The **harness** around the model decides which of these operations are available and when they are used, and today such visual harnesses are designed by hand, one domain at a time. **EvoVisualHarness** evolves a **visual harness** for each task family around a frozen executor: **visual tools** whose inputs and outputs carry images, together with the **visual skills**, **visual memory** and **visual workflow** that decide when and how the agent looks.

You give it a task description and a train batch; a proposer model writes candidate harnesses as code, a frozen executor runs them, and a gate keeps a candidate only if it beats the incumbent on paired questions — and, if it shows the agent images, only if its score falls when those images are taken away. What comes back is a readable harness package in [HarnessTTT](https://github.com/SaFo-Lab/HarnessTTT)'s format and a **visual harness library** of the tools, skills and harnesses that were accepted, with the evidence that admitted each.

<p align="center">
  <img src="assets/overview.png" alt="Overview of EvoVisualHarness" width="100%">
</p>

*Figure 1. Left: the visual operation taxonomy, 42 operations in eight families, from which the proposer composes visual tools. Centre: task-specific evolution for one task family; the proposer reads the taxonomy, the library and the incumbent's trajectories and verdicts and writes a candidate harness h, which wraps the frozen executor; a gate accepts h only if it beats the incumbent and, when it produces images, only if those images are relied on. Right: the library stores accepted tools, skills and harnesses, is retrieved for the next family, and can be loaded into other agents.*

### Key Results

| | |
|---|---|
| **6.0× / 3.5×** | On EngiBench Photonics2D and Thermoelastic2D, the evolved harnesses score 6.0 and 3.5 times higher than VISTA, a hand-designed visual harness whose views go unused or lower its score outside its home domain |
| **65.3% vs 64.0%** | On BabyVision visual tracking (25 held-out questions), starting from a harness with no tools and without access to VISTA's design, evolution reaches VISTA's accuracy with a visual tool of its own |
| **−10.7 points** | Blanking that tool's images costs 10.7 of its 17.3-point gain over the tool-less seed: most of the gain comes from the views it learned to produce |

<sub>Numbers from the draft's abstract and introduction; they will be updated from the paper's final tables.</sub>

---

## Installation

```bash
git clone https://github.com/SaFo-Lab/EvoVisualHarness.git && cd EvoVisualHarness   # TODO(authors): release URL
pip install -e .                                       # packages: evovisualharness, inner, outer (+ src/pipeline.py)
cp config/local.env.example config/local.env           # endpoint, model names, the key FILE, Slurm account
python3 scripts/setup/setup_dataset.py --babyvision    # only for BabyVision and the VISTA baselines: pinned VISTA + BabyVision
python3 scripts/setup/setup_dataset.py --discovery     # only for cp26 / heilbronn11 seeds; pip install -e ".[discovery]" for EngiBench
bash scripts/setup/preflight.sh                        # imports, the runtime audit (no API), one call to each model
```

Any OpenAI-compatible chat-completions endpoint works: set `EVH_API_BASE`, the model names `EVH_EXECUTOR`, `EVH_PROPOSER` (and `EVH_JUDGE` for judged answers) in `config/local.env`, and point `EVH_API_KEY_FILE` at a file that holds the key (mode 0600, outside the repository); a key is never put on a command line or in a log. Several keys, one per line, form a **key pool**: calls rotate over them, so parallel rollouts add up the endpoint's per-key rate limits, and a refused or exhausted key is set aside while the run goes on. The paper uses DeepSeek-v4.1-flash as the frozen executor and GPT-5.6 or Claude Opus 5.5 as the proposer. Python ≥ 3.10. FrameStream, GlyphStream and your own task families need no download. Operations guide: [`docs/pipeline_guide.md`](docs/pipeline_guide.md).

---

## Quick Start

### Optimize a visual harness for your own task

The user gives a task description and a train batch; EvoVisualHarness returns the evolved visual harness and the visual harness library.

```python
import evovisualharness as evh

# a train batch: one image (or a frame stream) per question, with its reference answer
train_batch = [
    {"image": "data/maze_001.png", "question": "Which entrance reaches the exit? (A) top (B) left (C) right",
     "answer": "B", "type": "maze"},
    {"image": "data/lines_001.png", "question": "Which letter is the number 3 connected to?",
     "answer": "D", "type": "connect"},
    # ...
]

if __name__ == "__main__":             # rollouts run in spawned processes, which import this script
    task = evh.Task.from_examples(
        "my-visual-task",
        "Each question shows a diagram of paths; answer by following them.",   # facts about the task, for the proposer
        train_batch,
        answer="exact",                 # or "judge": the judge model (EVH_JUDGE) grades free-form answers
    )
    result = evh.optimize(task, rounds=3, proposals_per_round=4)

    print("Visual harness:", result.best_harness_path)     # agent.yaml, system.md, tools/, custom_tools/, middlewares/ ...
    print("In-loop score:", result.best_score)              # on the gate questions; measure held-out ones with run_harness
    print("Visual harness library:", result.library_path)  # index.json + every accepted harness, with its evidence
```

The train batch is split, stratified by `"type"`, into the questions the proposer studies (feedback) and the questions acceptance is decided on (gate), which the proposer never sees one by one; examples passed as `test_batch=` stay out of the loop. Every rollout runs in its own process, and the loop writes `runs/<campaign>/<name>/` (each candidate package with its rollouts and evidence, `state.json`), so a killed call resumes where it stopped. `optimize()` is the configuration-file entry point `python3 src/pipeline.py <config.yaml>` in Python form.

What you get back is a directory in HarnessTTT's package format:

```text
r2_1_<candidate>/                     # the evolved visual harness
├── agent.yaml                        # mount graph: tools, skills, middlewares, sub-agents, max_iterations, keep_images
├── system.md                         # evolved executor system prompt
├── tools/*.tool.yaml                 # tool schemas
├── custom_tools/*.py                 # generated visual tools: run(ctx, args), images out through ctx.show
├── middlewares/*.py                  # generated hooks: on_start, after_tool, before_answer, before_model, on_frame
├── skills/*/SKILL.md                 # visual skills, loaded on demand
├── subagents/*.md                    # sub-agents the harness or the executor can consult
├── spec.json                         # the proposer's artifact, for provenance and for building on it
├── STRUCTURE.md                      # a readable card: every part and the workflow it implements
├── evaluation.json                   # its rollouts, its evidence twin's rollouts, and the gate's verdict
└── targeted.json                     # the gate on the questions where its parts acted (with confirmation passes)
```

### Run an evolved harness on a different executor

A package is a file tree, so it runs with any executor the endpoint serves, with no further evolution - measure it on
held-out questions, next to its evidence twin:

```python
for blank in (False, True):
    row = evh.run_harness(result.best_harness_path, task, split="test", blank_visual=blank,
                          executor_lm="<another-model>")       # default: EVH_EXECUTOR
    print("evidence twin" if blank else "held-out", row["mean"])
```

`blank_visual=True` runs the **evidence twin**: every view the harness produces comes from another question of the same type (`twin_mode: swap`, the default; `black` blanks them instead), while the executor still sees the true question. A harness whose score does not fall under its twin is not using its views. The same from the shell: `python -m inner.cli.run_harness --harness <pkg> --task <task> --split <split> [--blank-visual] --tag <name>`.

### Bring your own task

`Task.from_examples` writes a task family as a directory - `task.json` (name, description, `answer`: `exact` or
`judge`, optional memory caps) and `examples.jsonl` (one question per line: `question`, `answer`, `image` or `frames`,
optional `type` and `"split": "test"`) with its images - and registers it as `custom:<dir>`, so every rollout process can
read it; `python examples/quickstart_custom_task.py --examples my_task.jsonl --name my-task` does the same from a JSONL
file. A family whose questions are generated (like FrameStream) or come from a benchmark loader (like BabyVision) is a
module under `src/inner/tasks/` with `split()`, `seeds_for()`, `task_id_of()`, a task class (`text`, `image()`,
`extract()`, `exact()`, `judge()`, and `frames()` for a stream) and an optional `PROPOSER_NOTE` (facts about the task,
never a way to solve it), registered in `src/inner/tasks/registry.py`.

### Built-in task families

```python
task = evh.examples.babyvision.init_task()     # the paper's protocol: VISTA's 39 questions, 14 selection / 25 held-out
task = evh.examples.framestream.init_task()    # 8-frame scenes streamed to the harness; the executor sees the last frame
task = evh.examples.glyphstream.init_task()    # the same questions about letters code cannot read; memory capped by pixels
task = evh.load_task("photonics2d")            # discovery: the harness renders every view from the design state
```

From the command line, one YAML file per run:

```bash
python3 src/pipeline.py config/pipelines/babyvision.yaml                    # 3 rounds x 4 proposals on 14 selection questions
python3 src/pipeline.py config/pipelines/babyvision.yaml --name run_b       # a second, independent run
sbatch ... scripts/pipeline/job.sh bv_a src/pipeline.py config/pipelines/babyvision.yaml --name bv_a   # on Slurm
```

---

## How It Works

Each round turns the incumbent's rollouts into at most one accepted change:

1. **Plan** — the proposer brainstorms the dimensions it would explore and ranks them; the round takes the top ones, then picks the rest by maximal marginal relevance against everything archived, keeping slots for ideas built on other archived parents.
2. **Propose** — each dimension becomes one candidate harness, written as a patch over a parent (the incumbent, an archived candidate, or several combined). The proposer reads the incumbent's trajectories and verdicts, example questions with the executor's answers (never the reference answers), the refused candidates with their reasons, the library, and the visual operation taxonomy.
3. **Validate** — generated code passes a static gate and a sandboxed self-test before any rollout; a tool that crashes, stalls, returns the same output for different inputs, or returns too many images is refused. A code audit refuses any candidate whose code emits a conclusion that does not depend on the image.
4. **Roll out & gate** — every survivor runs on the gate questions beside a fresh measurement of the incumbent. It **helps** if it wins on paired questions (one-sided sign test, α = 0.125); if it shows images, it is **relied on** only if it also beats its evidence twin (β = 0.25). A part is judged on the questions where it acted, and may not cost more than two questions elsewhere.
5. **Accept** — the best accepted candidate becomes the incumbent and enters the library; the round's two best candidates are also combined into one more candidate (crossover).

A **visual harness** is the object of search (paper, Eq. 1):

| Component | | What it controls | In a package |
|---|---|---|---|
| Visual tools *T_v* | visual | views computed from the image or state | `custom_tools/*.py` (+ `tools/*.tool.yaml`); executor-invoked, or auto-run before the first turn |
| Visual skills *K_v* | visual | when to look and how to read a view | `skills/*/SKILL.md` |
| Visual memory *R_v* | visual | which views stay in context; what is kept across turns and frames | `keep_images`, `ctx.memory_*`, `before_model` hooks |
| Visual workflow *W_v* | visual | views produced without a request | `auto_tool`, `on_start`, `after_tool`, `on_frame` hooks |
| Prompt *p* | general | task instructions | `system.md` |
| Hooks *k* | general | actions at fixed points of the loop | `middlewares/*.py`, `turn_reminder` |
| Budget *b* | general | model calls per question (shared by executor turns and sub-agents) | `max_iterations` |

Generated tools and hooks are plain Python with one entry point (`run(ctx, args)`, or a named hook); `ctx` exposes the observation, pixels, crops, drawing, `show()`, visual memory, sub-agents and the frame index, and nothing else (no file, network or subprocess access). The **visual operation taxonomy** (`config/visual_taxonomy.json`) gives the proposer 42 operations in eight families — select 8, perceive 8, annotate 9, readout 7, transform 1, synthesize 5, symbolic 2, logic 2 — with 13 task-property priors, 8 design principles and 26 entries of negative evidence; it is prior knowledge, not a checklist. Code map: proposer side `src/outer/` (proposing, genome and compiling, reviewer, reward, rounds, library), executor side `src/inner/` (runtime, task families, initial harnesses, VISTA baselines), loop `src/pipeline.py`, API `src/evovisualharness/`.

---

## Tasks

| Task family | Registry name | Input | Metric | In this release |
|---|---|---|---|---|
| BabyVision visual tracking | `babyvision` | one image, one question | accuracy (official judge) | yes (`setup_dataset.py --babyvision`) |
| FrameStream | `framestream` | 8-frame stream; the executor sees the last frame | accuracy (exact) | yes (synthetic) |
| GlyphStream | `glyphstream` | 8-frame stream of letters; image memory ≤ one frame of pixels | accuracy (exact) | yes (synthetic) |
| Your own family | `custom:<dir>` | images or frame streams with questions | exact match or judge | yes (`Task.from_examples`) |
| Circle packing, n=26 | `cp26` | discovery: program → packing | sum of radii | yes (`--discovery`) |
| Heilbronn triangles, n=11 | `heilbronn11` | discovery: program → points | min triangle area | yes (`--discovery`) |
| EngiBench Beams2D / Photonics2D / Thermoelastic2D | `beams2d`, `photonics2d`, `thermoelastic2d` | discovery: program → design | problem objective | yes (`.[discovery]`) |
| ARC-AGI-3, OfficeQA, and the discovery tasks of Figures 2–3 | — | — | — | not yet |

<p align="center">
  <img src="assets/tasks.png" alt="The eight discovery tasks of the paper" width="100%">
</p>

*Figure 3 (paper). The eight discovery tasks: what a view of a candidate looks like on each. No benchmark supplies an image; the harness must render such a view for itself.*

<p align="center">
  <img src="assets/discovery.png" alt="Score after each evolution round on the discovery tasks" width="100%">
</p>

*Figure 2 (paper). Score after each evolution round on the discovery tasks, round 0 being the seed harness shared by every method; a flat segment is a round in which no candidate was accepted. The curves are placeholders in the current draft.*

---

## Visual Harness Library

```text
runs/<campaign>/library/
├── index.json                  # {"harnesses": [...], "operations": [...]}
└── <family>/<package>/         # every accepted harness, whole
```

Each `harnesses` entry records the family, the package, its rationale, its in-loop score and the evidence that admitted it — fixes and breaks against the incumbent, whether its views were relied on, and how much its twin lost. Each `operations` entry is a generated tool that was actually called in the acceptance rollouts, with its code and description; tools never called are trimmed. When a new family is evolved, the proposer reads entries from other families first, so a tool built for one family can be adapted instead of rewritten; one library is shared by every run of a campaign (`library:` points several campaigns at one). Tools are self-contained Python with a declared schema and skills are `SKILL.md` documents, the format agent skill systems load.

---

## Released Harnesses

Evolved packages will be released with the paper (TODO(authors): location). Every package is a complete harness in
HarnessTTT's format:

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

Run one with `evh.run_harness(package_dir, task, ...)` (or `python -m inner.cli.run_harness --harness <package_dir>`).
Use the whole directory: prompt, tools, hooks, sub-agents and control parameters define the artifact together.

---

## When EvoVisualHarness Shines

- **Frozen or API-only multimodal models** — nothing is fine-tuned; what is learned is a file tree the model runs with.
- **Visual tasks where looking again pays** — mazes, diagrams, designs, frame streams: tasks where the decisive information is in an image and a better view changes the answer.
- **Tasks with no image to answer about** — discovery and design tasks, where every view must be rendered from the state by the harness itself.
- **Small train batches** — a handful of questions per type is enough for the paired gate to refuse what does not help.
- **Auditable artifacts** — every accepted change is a named file, accepted with its evidence, including whether its images were used.

---

## Release Scope

**Included:** the evolve loop (`src/pipeline.py`, `src/outer/rounds/`) with its proposer (`src/outer/proposing/`, prompts in `src/outer/harness/`), the visual operation taxonomy (`config/visual_taxonomy.json`), the spec and compiler (`src/outer/genome/`, `src/outer/compiling/`), validation and the code audit (`src/outer/reviewer/`, `src/outer/rounds/evolve.py`), the gate and the evidence twin (`src/outer/reward/`), the visual harness library (`src/outer/library/`); the executor runtimes for question answering and discovery with their sandbox for generated code (`src/inner/runtime/`); the task families above; the initial harnesses and the VISTA baselines (`src/inner/harness*`, `src/inner/baselines/`); contract tests that run the whole loop with scripted models and no API (`pytest scripts/tests`); the Slurm wrapper (`scripts/pipeline/job.sh`) and the harness inspector (`scripts/tools/inspect_harness.py`).

**Not included:** the external checkouts (VISTA, BabyVision, SkyDiscover — fetched at pinned commits by `scripts/setup/setup_dataset.py`, `config/dataset/sources.json`), model endpoints and keys, run directories, and released evolved harnesses. The ARC-AGI-3 and OfficeQA families, the baselines other than VISTA, and the discovery tasks of Figures 2–3 are not in this release yet.

---

## Further Reading

- **Operations guide:** [`docs/pipeline_guide.md`](docs/pipeline_guide.md) — configuration, Slurm, resuming, measuring held-out accuracy with the twin, inspecting candidates
- **Code:** [`src/inner/README.md`](src/inner/README.md) (executor side), [`src/outer/README.md`](src/outer/README.md) (proposer side), [`dataset/README.md`](dataset/README.md) (external data)
- **Package format:** [HarnessTTT](https://github.com/SaFo-Lab/HarnessTTT)
- **Paper:** EvoVisualHarness: Evolving Task-Specific Visual Harnesses for Multimodal Agents (draft; TODO(authors): link)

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
  note   = {TODO(authors): authors and arXiv identifier}
}
```
