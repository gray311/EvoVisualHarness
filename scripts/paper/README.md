# Reproducing the paper's BabyVision table (Table 4)

Table 4 reports accuracy on VISTA's 39 Visual Tracking questions of BabyVision, 2 passes each, as VISTA reports them:
the 14 **selection** questions (`paper_selection`, 7 Maze + 7 Connect the lines; the only ones a method may search on)
and the 25 **held-out** questions (`paper_heldout`, 13 + 12), shown together and, beside them, the held-out part alone.
A visual harness is also measured with its views blacked out (the evidence twin).

## The protocol

| | |
|---|---|
| Executor and proposer | `azure/openai/gpt-5.6-sol`, reasoning effort xhigh, for every method |
| Calls per question | at most 12 executor calls; the last one has no tools and is asked for the answer |
| Scoring | BabyVision's `\boxed{}` extraction, exact match, else the official LLM judge (`EVH_JUDGE`); a transport failure is not scored |
| Search | the 14 selection questions only; a method that needs disjoint training and validation sets uses `paper_selection ∩ dev_feedback` (6) and `paper_selection ∩ dev_gate` (8) |
| Search budget | at most 3 rounds of each method's search (EvoVisualHarness: 3 rounds of 4 proposals; Meta-Harness: 3 rounds of 4 candidates; ViewCraft, VisualEvolve: 3 rounds; GEPA: 3 epochs over the 14 training questions); one run each. A rollout budget can be set instead (`--rollouts`; `babyvision_table4.py budget` reads EvoVisualHarness's) |
| Starting point | each method's own; GEPA and Meta-Harness start from our seed's prompt and runtime (the Base row) |

## Setup

```bash
cp config/local.env.example config/local.env      # endpoint, the key file, models (EVH_EXECUTOR, EVH_PROPOSER,
                                                  # EVH_JUDGE), EVH_EFFORT=xhigh
python scripts/setup/setup_dataset.py --babyvision                 # VISTA + BabyVision, pinned
python3 scripts/paper/baselines/setup_baselines.py --all           # the baselines, pinned and patched, in .deps/baselines
```

Run `setup_baselines.py` with the Python the baselines run under (we use the `python:3.12` container image): each
baseline gets a virtual environment of its own, and Claude Code, OpenCode and Codex their pinned native binaries.

## 1. Base, VISTA and EvoVisualHarness

```bash
python scripts/paper/babyvision_table4.py run      # two evolve runs, then every measurement; idempotent
python scripts/paper/babyvision_table4.py budget   # the baselines' rollout budget B, from the two runs
```

## 2. The gateway

Every baseline reaches the model only through `baselines/gateway.py`, one job in the main environment. It holds the keys
and sends each call with our runtime's settings, whatever the baseline asks (effort, token cap; no sampling
parameters); it scores selection questions for the baselines that score their own candidates while they search, and
no other question; it counts each baseline's rollouts and holds the coding agents to the 12-call cap.

```bash
G=$RUN_ROOT/paper_bv/baselines/gateway
python scripts/paper/baselines/gateway.py --host 0.0.0.0 --port 8790 --log $G/calls.jsonl \
    --token-file $G/token --addr-file $G/addr --score-split paper_selection \
    --alias bv-executor=$EVH_EXECUTOR --alias bv-proposer=$EVH_PROPOSER \
    --alias bv-verifier=$EVH_EXECUTOR --alias bv-aux=$EVH_EXECUTOR --cap cc-=12 --cap oc-=12
```

## 3. The baselines

Each adapter has steps for the main environment (`prepare`, `export`: the questions, never an answer; `collect`: the
verdicts) and steps that run the baseline's own code (`run`, `train`, `final`). Those run in a container that sees
only the baseline's checkout, the adapter folder, the stage or run directory and the gateway directory, with an empty
directory over the container's home and a cleared environment, so neither the method nor the code its model writes can
read an answer, a key or the user's files:

```bash
srun --container-image=python:3.12 --no-container-mount-home \
     --container-mounts=$DEPS/<name>:$DEPS/<name>:ro,$PWD/scripts/paper/baselines:$PWD/scripts/paper/baselines:ro,\
$STAGE:$STAGE,$G:$G:ro,$EMPTY:/root \
     env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/root LANG=C.UTF-8 $DEPS/<name>/.venv/bin/python <adapter> run ...
```

| Row | Adapter | Steps |
|---|---|---|
| Claude Code, OpenCode | `baselines/agents/run_agents.py` | `export`; `run --agent claude-code\|opencode`; `collect` |
| PyVision | `baselines/pyvision/run_pyvision.py` | `export [--twin black\|swap]`; `run`; `collect` |
| GEPA, Meta-Harness | `baselines/hermit/run_hermit.py` | `prepare`; `train --method gepa\|mha --rounds 3`; `export`; `final`; `collect` |
| ViewCraft | `baselines/viewcraft/run_viewcraft.py` | `prepare`; `train --rounds 3`; `export [--twin]`; `final`; `collect` |
| VisualEvolve | `baselines/visualevolve/run_visualevolve.py` | `prepare`; `train --rounds 3`; `export [--twin]`; `final`; `collect` |

Measurements are named `<tag>_selection`, `<tag>_heldout`, `<tag>_selection_twin_black`, `<tag>_heldout_twin_black`
with the tags `claude_code`, `opencode`, `pyvision`, `gepa`, `meta_harness`, `viewcraft`, `visualevolve`; the table
reads the first 2 passes of each. A harness measured earlier on all 39 questions enters the table with
`babyvision_table4.py import NAME ALL.json [BLACK.json]`.

What runs as its authors wrote it, and what we changed:

- **PyVision**: its prompt, message format, code executor and parsing, unchanged; the loop is a copy of
  `evaluate_single_data` with the 12-call cap (the official loop has none).
- **GEPA, Meta-Harness**: hermit's evolvers, unchanged; `hermit/rollout_budget.patch` adds `trainer.budget.rollouts`
  (hermit counts every task execution, the Trainer's and its Evolver's), so the search stops at the budget and is
  finalized as at any other budget. Meta-Harness's proposer is Codex; as hermit has it, the adapter's tools see no image.
  hermit's own bubblewrap sandbox is not available in the container (`sandbox.enforce: best_effort`, which hermit warns
  about); the container is the sandbox, as above.
- **ViewCraft**: its search (`scripts/evolve.py`) from its own BabyVision start and its runtime for the final answers;
  patches: no executor cache (a question's passes are identical requests), a token floor for the optimizer, the evidence
  checks under a role of their own (`bv-verifier`, outside the 12-call cap), a run cut short is scored instead of
  ending the search, the rollout budget (counted in its ledger), the evidence twin.
- **VisualEvolve**: its coordinator, optimizer, MemoryAgent, worker and crop seed; patches: the gateway scores (no
  answer in the validation files), a validation sample whose runs all errored counts as wrong, the 12-call cap with a
  tool-free last call, tool images re-sent as user messages, the prompt names the real image file, timeouts for xhigh,
  the gateway token kept from the code its models write. Its optimizer reads the Execute questions' answers, by design.
- **Claude Code, OpenCode**: the pinned native binaries with their own prompts, tools and loops, GPT-5.6 as the model,
  web tools off, a `python3` with the image libraries PyVision's environment has. The gateway holds each question to 12
  calls the way our runtime does.

Every patch is in `baselines/<name>/patches/` (hermit's in `baselines/hermit/`), with its reason in its header.

## 4. The table

```bash
python scripts/paper/babyvision_table4.py summary  # table4.md, table4.tex, table4.json from every measurement so far
```
