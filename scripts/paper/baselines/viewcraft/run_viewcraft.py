#!/usr/bin/env python3
"""ViewCraft (Xu et al., 2026; github.com/Little-Fridge/ViewCraft at the pinned commit) on BabyVision, by its own code:
its custom-task runner (``scripts/evolve.py``: joint evolution of SKILL.md, VIEW.yaml and LAYOUT.yaml, the paired gate,
the evidence checks, the strategy book) from its own BabyVision start (``viewcraft.initial``), and its runtime
(``run_static_item``, as ``scripts/predict.py`` runs it) for the final answers. On the footing of Table 4:
- the search sees the 14 selection questions only, split as ViewCraft needs them into training and gate questions that
  share no image: ``paper_selection ∩ dev_feedback`` (6) and ``paper_selection ∩ dev_gate`` (8), each x 2 passes as rows
  of their own. No row holds an answer: ViewCraft's reward (score.py) asks the gateway (``POST /t/viewcraft/score``,
  loose: the answer field is the answer), which says right or wrong;
- the executor is ``bv-executor``, the optimizer ``bv-proposer``, the evidence checks ``bv-verifier``: GPT-5.6 at xhigh
  through the gateway, which sets the effort, the token cap and the sampling;
- at most 12 executor calls per question: 11 observation steps, then the final answer ViewCraft forces when they run
  out. The evidence checks (one call per run, one per question) are evaluation machinery, as our evidence twin is, and
  outside the cap;
- the search runs at most ``--rounds`` rounds (Table 4: 3, as every method's search). ``--rollouts B`` can cap it at a
  rollout budget as well: a batch of runs starts only while the run's ledger holds fewer than B units (a unit: one
  question pass run by the executor at one config, training or gate, the seed's included), so the search ends less
  than one batch (16 runs) past B. The count is in R/rollouts.json either way.
The patches (patches/, applied in order at setup): 01 no executor cache (the passes of a question are identical
requests), 02 a token floor for the optimizer (its caps are fixed at its call sites), 03 the evidence checks under a
role of their own, 04 a run cut short by the step budget or a malformed action is scored instead of stopping the
search, 05 the rollout budget, 06 the evidence twin.

    V=scripts/paper/baselines/viewcraft/run_viewcraft.py
    # main environment: the search's questions (no answers) and the questions to measure
    python $V prepare --out T
    python $V export --split paper_heldout --passes 3 --stage S [--twin black|swap]
    # ViewCraft's environment, where no answer or key can be read (G holds the gateway's address and token)
    $VIEWCRAFT_PY $V train --task T --run R --gateway G --rounds 3
    $VIEWCRAFT_PY $V final --run R --gateway G --stage S
    # main environment: the verdicts
    python $V collect --stage S --tag viewcraft_heldout

Under the evidence twin (``export --twin``) every view ViewCraft renders - zoom crops, pixel transforms, layouts, note
canvases - is cut from a black image of the question's size (black) or from the other question's image (swap), and
under black arrives black; the question's own overview, the task, is shown as the real image throughout (marks
ViewCraft draws on it are then not shown). ``train``
resumes an interrupted search when rerun with the same arguments and the gateway at the same address (ViewCraft's run
identity includes the endpoint).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("EVH_ROOT") or HERE.parents[3])
VIEWCRAFT = REPO / ".deps" / "baselines" / "viewcraft"
PASSES = 2                                  # selection passes per search row, as EVH's gate
BUDGET = {"observations": 11, "max_images_per_request": 6}     # + the forced answer: 12 calls; 6 images: ViewCraft's
TIMEOUT = 3600                              # seconds without a byte (the gateway keeps a slow call alive meanwhile)
RUN_ID = "search"


def prepare(out: Path, limit: int | None = None) -> None:
    """The search's task: ``data.jsonl`` (the 6 training and 8 gate questions x 2 passes, a row per pass, the question's
    id where ViewCraft keeps the answer), the images and ViewCraft's reward (score.py). ViewCraft's task format also
    wants a test split, which a search never runs: one placeholder row. ``limit``: the first few questions of each part
    only, for a smoke test."""
    sys.path.insert(0, str(Path(os.environ.get("EVH_SRC") or REPO / "src")))
    from PIL import Image
    from inner.tasks.babyvision import BabyVisionTask, split
    selection = set(split("paper_selection"))
    dev = {"train": split("dev_feedback"), "gate": split("dev_gate")}
    parts = {part: sorted(selection & set(ids)) for part, ids in dev.items()}
    assert (len(parts["train"]), len(parts["gate"])) == (6, 8) and set(parts["train"] + parts["gate"]) == selection
    if limit:
        parts = {part: ids[:limit] for part, ids in parts.items()}
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for part, ids in parts.items():
        for bv_id in ids:
            t = BabyVisionTask(bv_id)
            image = f"images/{bv_id}{t.question.image.suffix.lower()}"
            shutil.copyfile(t.question.image, out / image)
            rows += [{"id": f"bv{bv_id}_p{p}", "question": t.text, "images": [image], "answer": bv_id,
                      "group_key": f"bv{bv_id}", "split": part} for p in range(1, PASSES + 1)]
    Image.new("RGB", (16, 16), (128, 128, 128)).save(out / "images" / "placeholder.png")
    rows.append({"id": "placeholder", "question": "(not a question: the test split ViewCraft's task format requires)",
                 "images": ["images/placeholder.png"], "answer": -1, "group_key": "placeholder", "split": "test"})
    (out / "data.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "split.json").write_text(json.dumps(parts, indent=1))
    shutil.copyfile(HERE / "score.py", out / "score.py")
    print(f"task: train {len(parts['train'])} x {PASSES}, gate {len(parts['gate'])} x {PASSES} rows -> {out}")


def _gateway(gateway: Path, tag: str, root: Path) -> tuple[dict, str]:
    """The environment ViewCraft runs in (the gateway's token as its key, its reward's URL, its run root) and the
    chat-completions URL of the tag."""
    addr = (gateway / "addr").read_text().strip()
    env = dict(os.environ, VIEWCRAFT_GATEWAY_TOKEN=(gateway / "token").read_text().strip(),
               VIEWCRAFT_SCORE_URL=f"{addr}/t/{tag}/score", VIEWCRAFT_RUNS_ROOT=str(root),
               VIEWCRAFT_CACHE_ROOT=str(root / "cache"), VIEWCRAFT_LIMITER="process")
    return env, f"{addr}/t/{tag}/v1/chat/completions"


def _models(url: str) -> dict:
    """ViewCraft's model config: the roles under the gateway's aliases, no client-side rate limit; the effort, the token
    cap and the sampling are the gateway's."""
    def role(name: str, **kw) -> dict:
        return {"resolved_id": name, "transport": "standard", "provider": "gateway",
                "api_key_env": "VIEWCRAFT_GATEWAY_TOKEN", "max_tokens_field": "max_tokens", "timeout_s": TIMEOUT, **kw}
    return {"models": {"executor": role("bv-executor", answer_max_tokens=64000, cache=False),
                       "optimizer": role("bv-proposer", min_tokens=64000),
                       "verifier": role("bv-verifier")},
            "endpoints": {"standard": url, "passthrough": url},
            "throughput": {"default_provider_rpm": 0}, "run": {"seed": 42}, "evolution": {}}


def rollouts(run: Path, budget: int) -> dict:
    """The search's rollouts, from ViewCraft's ledger (a unit: one question pass run by the executor at one config),
    written to ``R/rollouts.json``. A unit rerun after a crash counts once."""
    db = run / RUN_ID / "ledger.sqlite"
    rows = (sqlite3.connect(db).execute("SELECT split, state, COUNT(*) FROM units GROUP BY split, state").fetchall()
            if db.exists() else [])
    count = {"budget": budget, "spent": sum(n for *_, n in rows),
             "units": [{"split": s, "state": state, "n": n} for s, state, n in rows]}
    (run / "rollouts.json").write_text(json.dumps(count, indent=1))
    return count


def train(task: Path, run: Path, gateway: Path, budget: int | None, viewcraft: Path, workers: int,
          rounds: int | None) -> int:
    """ViewCraft's search (``scripts/evolve.py``) from its BabyVision start, with its own defaults but for the rounds:
    ``rounds``, or, with a rollout budget alone, enough for the budget to end the search (twice the gate evaluations it
    pays for)."""
    import yaml
    run.mkdir(parents=True, exist_ok=True)
    env, url = _gateway(gateway, "viewcraft", run)
    (run / "models.yaml").write_text(yaml.safe_dump(_models(url), sort_keys=False))
    sys.path.insert(0, str(viewcraft))
    from viewcraft.initial import initial_coordinates
    initial_coordinates("babyvision").write_snapshot(run / "initial_skill")
    rows = [json.loads(line) for line in (task / "data.jsonl").read_text().splitlines()]
    n = {part: sum(r["split"] == part for r in rows) for part in ("train", "gate")}
    spec = {"data": str(task / "data.jsonl"), "initial_skill": str(run / "initial_skill"), "answer_style": "short_text",
            "scorer": f"{task / 'score.py'}:score", "seed": 42, "budget": BUDGET,
            "evolution": {"rounds": rounds or 2 * math.ceil(budget / n["gate"]), "train_batch_size": n["train"],
                          "max_submissions_per_round": 4, "max_gate_evaluations_per_round": 2,
                          "gate_question_cap": 0, "test_question_cap": 0, "strategy_book": True,
                          "viewcraft_visual_fallback": True, "rollout_budget": budget or 0}}
    (run / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    cmd = [sys.executable, str(viewcraft / "scripts" / "evolve.py"), "--task", str(run / "task.yaml"),
           "--config", str(run / "models.yaml"), "--run-id", RUN_ID, "--workers", str(workers)]
    if subprocess.call(cmd + ["--check"], env=env):
        return 1
    print("===", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, env=env)
    count = rollouts(run, budget or 0)
    print(f"rollouts: {count['spent']} (budget {budget or 'none'}); final skill: "
          f"{run / RUN_ID / 'arms/viewcraft/snapshots/final'}")
    return rc


def final(run: Path, gateway: Path, stage: Path, viewcraft: Path, parallel: int) -> int:
    """The final skill on the exported questions, by ViewCraft's runtime as scripts/predict.py runs it, under the twin
    of ``stage.json``: a row per (question, pass) in S/out.jsonl, scored afterwards. The answer field is the answer: it
    goes in as ``\\boxed{...}`` unless it holds one; the executor's last reply is kept in ``extra``."""
    import yaml
    qs = [json.loads(line) for line in (stage / "questions.jsonl").read_text().splitlines()]
    twin = json.loads((stage / "stage.json").read_text()).get("twin")
    task = yaml.safe_load((run / "task.yaml").read_text())
    env, url = _gateway(gateway, "viewcraft-final", stage / "viewcraft")
    (stage / "viewcraft_models.yaml").write_text(yaml.safe_dump(_models(url), sort_keys=False))
    os.environ.update({k: v for k, v in env.items() if k.startswith("VIEWCRAFT_")},
                      VIEWCRAFT_CONFIG=str(stage / "viewcraft_models.yaml"))
    sys.path.insert(0, str(viewcraft))
    from viewcraft.models import ModelClient, ModelFormatError, ModelUnavailable
    from viewcraft.runtime import run_static_item
    from viewcraft.schema import PublicItem, sha
    from viewcraft.views import render
    from viewcraft.views.config import Coordinates

    class Executor(ModelClient):
        """The executor for one question: its calls counted, its last reply and a transport failure kept."""
        def __init__(self):
            super().__init__("executor")
            self.calls, self.last, self.failed = 0, None, None

        def call(self, messages, **kw):
            self.calls += 1
            try:
                reply = super().call(messages, **kw)
            except (ModelFormatError, ModelUnavailable) as exc:
                self.failed = f"{type(exc).__name__}: {exc}"[:500]
                raise
            self.last = reply.content
            return reply

    coords = Coordinates.read_snapshot(run / RUN_ID / "arms" / "viewcraft" / "snapshots" / "final")
    budget = task["budget"]
    for q in qs:                                        # patches/06: views are cut from the twin
        if twin:
            render.TWIN[str(stage / q["image"])] = "black" if twin == "black" else str(stage / q["swap_image"])
    (stage / "trajectories").mkdir(exist_ok=True)

    def one(q: dict) -> dict:
        client, traj, harness_error = Executor(), None, None
        item = PublicItem(f"custom/s{q['seed']}", "custom", q["text"], (str(stage / q["image"]),))
        try:
            traj = run_static_item(item, coords, client, budget, sha(budget), arm="viewcraft", condition="normal",
                                   split="test", answer_style=task["answer_style"])
        except (ModelFormatError, ModelUnavailable):
            pass                                        # a transport failure: the client has it
        except Exception as exc:                        # ViewCraft's own failure: no answer, scored wrong
            harness_error = f"{type(exc).__name__}: {exc}"[:500]
        answer = traj.answer_text.strip() if traj else ""
        final_text = None if client.failed or not answer else answer if "\\boxed{" in answer else f"\\boxed{{{answer}}}"
        if traj:
            (stage / "trajectories" / f"{q['seed']}.json").write_text(json.dumps(traj.to_dict(), default=str))
            if not (final_text or client.failed or harness_error):
                harness_error = traj.error or f"no answer (status {traj.status})"
        return {"seed": q["seed"], "final_text": final_text, "model_calls": client.calls, "error": client.failed,
                "extra": {"raw_reply": client.last, "harness_error": harness_error,
                          **({"status": traj.status, "steps": traj.observation_steps,
                              "images_sent": traj.n_images_sent} if traj else {})}}

    out = stage / "out.jsonl"
    done = {json.loads(line)["seed"] for line in (out.read_text().splitlines() if out.exists() else []) if line.strip()}
    todo = [q for q in qs if q["seed"] not in done]
    print(f"viewcraft: {len(todo)} of {len(qs)} questions to run (twin={twin}) via {url}", flush=True)
    with ThreadPoolExecutor(parallel) as pool, out.open("a") as f:
        futs = {pool.submit(one, q): q for q in todo}
        for fut in as_completed(futs):
            q = futs[fut]
            try:
                row = fut.result()
            except Exception as exc:                    # the driver's own failure on this question
                row = {"seed": q["seed"], "final_text": None, "model_calls": 0, "error": None,
                       "extra": {"harness_error": f"{type(exc).__name__}: {exc}"[:500]}}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"  q{q['task_id']} p{q['pass']}: calls={row['model_calls']} error={row['error']} "
                  f"answer={row['final_text']!r} {row['extra'].get('status')}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, help="the first N questions of each part only (a smoke test)")
    t = sub.add_parser("train")
    t.add_argument("--task", type=Path, required=True)
    t.add_argument("--run", type=Path, required=True)
    t.add_argument("--gateway", type=Path, required=True, help="the gateway's directory: addr, token")
    t.add_argument("--rollouts", type=int, help="a rollout budget as well, or instead")
    t.add_argument("--viewcraft", type=Path, default=VIEWCRAFT, help="the pinned, patched ViewCraft checkout")
    t.add_argument("--workers", type=int, default=16, help="executor runs at a time (a gate evaluation is 16)")
    t.add_argument("--rounds", type=int, help="rounds of the search (Table 4: 3); default with --rollouts alone: "
                   "twice the gate evaluations the budget pays for")
    e = sub.add_parser("export")
    e.add_argument("--split", required=True)
    e.add_argument("--passes", type=int, required=True)
    e.add_argument("--stage", type=Path, required=True)
    e.add_argument("--twin", choices=("black", "swap"))
    f = sub.add_parser("final")
    f.add_argument("--run", type=Path, required=True)
    f.add_argument("--gateway", type=Path, required=True)
    f.add_argument("--stage", type=Path, required=True)
    f.add_argument("--viewcraft", type=Path, default=VIEWCRAFT)
    f.add_argument("--parallel", type=int, default=16)
    c = sub.add_parser("collect")
    c.add_argument("--stage", type=Path, required=True)
    c.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.out.resolve(), a.limit)
        return 0
    if a.cmd == "train":
        if a.rounds is None and a.rollouts is None:
            ap.error("give --rounds, --rollouts or both")
        return train(a.task.resolve(), a.run.resolve(), a.gateway.resolve(), a.rollouts, a.viewcraft.resolve(),
                     a.workers, a.rounds)
    if a.cmd == "final":
        return final(a.run.resolve(), a.gateway.resolve(), a.stage.resolve(), a.viewcraft.resolve(), a.parallel)
    sys.path.insert(0, str(HERE.parents[1]))                # scripts/paper: bv_common
    import bv_common
    if a.cmd == "export":
        print(f"exported {len(bv_common.export(a.split, a.passes, a.stage, twin=a.twin))} questions to {a.stage}")
    else:
        print(bv_common.collect(a.stage, a.tag, system="ViewCraft", meta={"by": "ViewCraft c1996d9", "cap": 12}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
