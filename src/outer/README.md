# src/outer — the proposer side (proposer + taxonomy + library → candidate visual harnesses → gate)

**Outer loop:** `P(h*, trajectories, taxonomy, library, refusals) → K candidate h`, each judged against the incumbent
`h*` by the frozen executor (`src/inner`). Only the harness changes; no model is trained.

## One round

```text
1. plan        the proposer brainstorms dimensions to explore and ranks them; the round takes the top ones (exploit),
               then picks the rest by maximal marginal relevance against the archive, keeping slots for dimensions
               built on archived parents and for novel ideas
2. propose     each dimension -> one candidate: a JSON spec, usually a patch over its parent (incumbent, archived
               candidate, or several combined); the proposer reads the incumbent's trajectories and verdicts, example
               questions with the executor's answers (never the references), refusals with reasons, the library and
               the visual operation taxonomy (config/visual_taxonomy.json)
3. validate    schema checks; the static gate and a sandboxed self-test of every generated tool and hook (frame streams
               streamed whole, in order); duplicates refused; a novelty judge rates each mechanism and audits its code -
               a conclusion that does not depend on the image is refused
4. roll out    every survivor on the gate questions, beside a fresh measurement of the incumbent in the same batch; a
               survivor that shows images also runs as its evidence twin
5. gate        helps: wins on paired questions (one-sided sign test, alpha); relied on: beats its twin (max(alpha, 0.25));
               targeted: judged on the questions where its parts acted (+2 passes for small scopes), net loss elsewhere
               at most 2 questions
6. crossover   the round's two best candidates combined into one more candidate, gated the same way
7. accept      at most one per round: the best by mean gain becomes the incumbent and enters the visual harness library;
               every candidate joins the archive with what its parts did; every refusal keeps its reason
```

## Files

| File | Role |
|---|---|
| `harness/system.md` | the proposer's system prompt for question-answering families: the design space (prompt, skills, tools, sub-agents, the five middleware hooks, visual memory, budget) and the runtime API reference - facts, never a way to solve a task |
| `harness/system_discovery.md` | the proposer's system prompt for discovery tasks |
| `proposing/propose.py` | the proposer's messages and calls: brainstorm, propose, task dossier, example images, focus hints, parsing; `spec_drift` |
| `genome/harness_spec.py` | the spec schema (`HarnessSpec`), per-family limits, patches and multi-parent combination |
| `compiling/materialize.py` | spec → runnable package (agent.yaml, system.md, tools, custom_tools, middlewares, skills, subagents, spec.json); `package_hash` |
| `reviewer/selftest.py` | cheap validation before any rollout: runs, degenerate, affordable, duplicate |
| `reward/evidence.py` | the gate: paired sign test against the incumbent, the evidence-twin test, the verdict cell |
| `reward/trajectory.py` | reading rollouts: where a part acted (idle outputs excluded), its influence against the noise floor, a usage summary per declared part |
| `rounds/evolve.py` | the loop: planning (brainstorm, MMR, lineages), proposals, validation, the code audit, rollouts, targeted gate, crossover, acceptance, archive, resume |
| `rounds/diversity.py` | component types and architectures of a candidate (declared and exercised), distances for MMR |
| `rounds/structure.py` | STRUCTURE.md: a readable card of every candidate's parts and workflow |
| `library/library.py` | the visual harness library: accepted packages and the tools they used, with their evidence, shared across families |

## Run

```bash
source config/env.sh
python3 src/pipeline.py config/pipelines/framestream.yaml          # one run (preflight first)
python3 src/pipeline.py config/pipelines/framestream.yaml --name b # a second, independent run
```

Run artifacts land in `$RUN_ROOT/<campaign>/<name>/`: `state.json`, `incumbent_r0/` and one directory per candidate
(`r<round>_<i>_<name>/` with the package, `STRUCTURE.md` and `evaluation.json`); the library in
`$RUN_ROOT/<campaign>/library/`.
