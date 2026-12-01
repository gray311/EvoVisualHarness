# Pipeline guide

How to run, resume, measure and inspect EvoVisualHarness runs. The Python API (`evovisualharness.optimize`) and the
command line (`python3 src/pipeline.py <config.yaml>`) run the same loop and write the same directories.

## 1. Configure the site

```bash
cp config/local.env.example config/local.env
$EDITOR config/local.env            # EVH_API_BASE, EVH_API_KEY_FILE, EVH_EXECUTOR, EVH_PROPOSER, EVH_JUDGE, Slurm account
source config/env.sh                # every launcher sources it; values already exported by the caller win
bash scripts/setup/preflight.sh     # imports, the runtime audit (no API), one call to each model
```

The key lives in the file `EVH_API_KEY_FILE` names (mode 0600, outside the repository) and is read on every call, so a
rotated key is picked up without restarting anything. `EVH_EFFORT` sends a reasoning effort with every call;
`EVH_STREAM=1` streams long calls on endpoints that drop idle connections.

## 2. One run = one configuration file

`config/pipeline.yaml` holds the defaults; a file in `config/pipelines/` overrides the keys it sets.

| Key | Default | Meaning |
|---|---|---|
| `task` | — | `babyvision`, `framestream`, `glyphstream`, `custom:<dir>`, or a discovery task (`cp26`, `photonics2d`, ...) |
| `campaign`, `name`, `run_root` | `evh`, task name, `runs` | the run directory `<run_root>/<campaign>/<name>/` |
| `seed_harness` | `src/inner/harness` | the harness the loop starts from (`src/inner/harness_discovery` for discovery tasks) |
| `library` | `<run_root>/<campaign>/library` | the visual harness library the run reads and adds to |
| `rounds`, `proposals` | 3, 4 | outer rounds; candidates per round (K) |
| `alpha` | 0.125 | level of the paired sign test against the incumbent (the twin's level is max(alpha, 0.25)) |
| `gate_split`, `gate_passes` | `gate`, 1 | the questions acceptance is decided on |
| `feedback_split`, `feedback_passes` | `feedback`, 1 | the questions the proposer studies; `null` = the gate questions |
| `gate_unit` | `question` | the sign test's unit: a question (its passes averaged) or a rollout seed |
| `twin_mode` | `swap` | the evidence twin's views: another question's (`swap`) or black (`black`) |
| `dimensions`, `mmr`, `exploit`, `other_parents` | on, 0.7, 2, 2 | how a round chooses what to try (brainstorm, MMR, exploit slots, archived parents) |
| `crossover`, `novelty`, `targeted` | on | crossover of the round's best two; novelty judge + code audit; per-scope gate |
| `k`, `evals` | 6, 20 | discovery tasks: paired seeds per candidate; evaluator calls per rollout |
| `archive_from` | `[]` | earlier run directories whose candidates join the archive as possible parents |

```bash
python3 src/pipeline.py config/pipelines/babyvision.yaml --dry-run     # print the resolved configuration
python3 src/pipeline.py config/pipelines/babyvision.yaml               # run (preflight first)
python3 src/pipeline.py config/pipelines/babyvision.yaml --name run_b  # an independent second run of the same version
```

Judge a change to the loop on at least two independent runs and a held-out test: a single run cannot tell a version
apart from noise.

## 3. Slurm

`scripts/pipeline/job.sh <name> <python args...>` runs one command on a compute node, logging to
`$RUN_ROOT/logs/<name>.log`. It snapshots `src/` when the job starts (`EVH_SRC`), so editing the tree while a run goes
cannot reach it, and it refuses a name that already has a log, so two submissions cannot write into each other.

```bash
sbatch -A "$EVH_SLURM_ACCOUNT" -p "$EVH_SLURM_PARTITION" -N 1 --ntasks-per-node 24 -t 23:59:00 \
    scripts/pipeline/job.sh bv_a src/pipeline.py config/pipelines/babyvision.yaml --name bv_a
```

The loop needs CPUs, not GPUs: models are called through the endpoint and every rollout runs in its own process
(`parallel` at a time).

## 4. What a run writes

```text
runs/<campaign>/<name>/
├── state.json                 # round, incumbent, its rollouts, the archive, refusals with reasons, history
├── incumbent_r0/              # a copy of the seed harness
└── r<round>_<i>_<name>/       # every candidate: the package, STRUCTURE.md, evaluation.json (rollouts, twin, verdict)
runs/<campaign>/library/       # index.json + accepted packages, shared by the campaign
```

A run killed at any point resumes from the last completed round when it is started again with the same configuration.
A round in which more than half of the rollouts crashed (an exhausted budget, revoked credentials, an endpoint outage)
stops the job without being recorded.

## 5. Measure a harness

In-loop scores are biased upward by selection. Report held-out questions, with the evidence twin:

```bash
python -m inner.cli.run_harness --harness <final> --task babyvision --split paper_heldout --passes 3 --tag final_bv
python -m inner.cli.run_harness --harness <final> --task babyvision --split paper_heldout --passes 3 --blank-visual --tag final_bv_twin
python -m inner.cli.run_harness --harness src/inner/baselines/vista_qa --task babyvision --split paper_heldout --passes 3 --tag vista_bv
```

Results go to `runs/measurements/<tag>.json` (every rollout, with its calls, hook events, memory operations, images
delivered and the transcript). Rollouts that failed on transport are kept but marked `crashed` and are excluded from
scores.

## 6. Inspect what the executor receives

`scripts/tools/inspect_harness.py` runs a harness's real code on real questions with a scripted model (no API) and
prints every message of the executor's first request - text, images and their sizes - with the hook events and memory
operations, saving the images under `runs/inspect/`. With `--run <run dir>` it prints one line per candidate: hook
errors, images delivered, sub-agent calls, memory operations, and images that arrive (almost) black.

```bash
python scripts/tools/inspect_harness.py <package> framestream 2000 2004
python scripts/tools/inspect_harness.py --run runs/evh/framestream framestream 2000 2001
```

## 7. Check the runtime

`python3 scripts/tests/runtime_audit.py` drives a synthetic harness that uses every kind of part through the runtime
with a scripted model and checks that each reaches the model where it should (tools, skills, sub-agents, the five hooks,
visual memory, the image cap, frame streams, the evidence twin). `pytest scripts/tests` runs it with the rest of the
contract tests, including one full round of the loop.
