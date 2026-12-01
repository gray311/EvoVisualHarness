#!/usr/bin/env python3
"""GEPA and Meta-Harness on BabyVision, run by hermit (github.com/Infini-AI-Lab/hermit at the pinned commit; GEPA is
gepa-ai/gepa at the commit hermit pins) on the footing of EvoVisualHarness:
- the acting agent is our seed runtime (task/agent/bv_agent.py) and the starting adapter our seed's system prompt, so
  both start from the Base row;
- the search sees the 14 selection questions only. GEPA reflects on minibatches of them (GEPA's default size, 3) and
  validates on 14 x 2 passes; Meta-Harness evaluates each candidate on 14 x 2. The gateway scores the replies
  (task/judge.py) and holds no other question's answer;
- the executor and the proposer (GEPA's reflection model; Meta-Harness's Codex) are GPT-5.6 at xhigh through the
  gateway, under the aliases bv-executor and bv-proposer;
- the search runs at most ``--rounds`` rounds (Table 4: 3, as EvoVisualHarness's 3 rounds of 4 proposals): Meta-Harness
  3 proposal rounds of k = 4 candidates; GEPA, which proposes one candidate per step, 3 epochs over the 14 training
  questions (5 steps each). ``--rollouts`` can cap it at a rollout budget as well (``trainer.budget.rollouts``, added
  by rollout_budget.patch: hermit counts every task execution, its own and its Evolver's);
- Meta-Harness's tools see no image (hermit's adapter tools run on the adapter's files): as hermit has it.
The final adapter then answers the questions ``bv_common.export`` wrote (held-out x 3, selection x 2) under a judge that
only keeps the reply (task/judge_record.py); ``collect`` scores the replies outside the run.

    H=scripts/paper/baselines/hermit/run_hermit.py
    # main environment: the task (selection questions only, no answers) and the seeds; the questions to measure
    python $H prepare --out T
    python $H export --split paper_heldout --passes 3 --stage S
    # hermit's environment, where no answer or key can be read (G holds the gateway's address and token)
    $HERMIT_PY $H train --method gepa --task T --run R --gateway G --rounds 3
    $HERMIT_PY $H final --task T --run R --gateway G --stage S
    # main environment: the verdicts
    python $H collect --stage S --tag gepa_heldout --method gepa
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("EVH_ROOT") or HERE.parents[3])
HERMIT = REPO / ".deps" / "baselines" / "hermit"
PASSES = 2                       # selection passes per candidate, as EVH's gate (config/pipelines/babyvision.yaml)
MAX_TURNS = 12
METHODS = {"gepa": ("prompt-only@1.0", "seed_prompt_only", "prompt_only"),
           "mha": ("meta-harness-adapter@1.0", "seed_mha", "meta_harness_adapter")}
TRANSPORT = re.compile(r"http|api|connect|timed? ?out|timeout|rate.?limit|429|5\d\d|gateway", re.I)


def contract(width: int, height: int) -> str:
    """Our runtime's contract (inner.runtime.qa._contract) for a harness without skills or frames; ``{tools}`` is filled
    by the agent with the tools it offers."""
    return "\n".join([
        "Authoritative runtime component contract (generated from the mounted agent.yaml):",
        f"- image: {width} x {height} pixels (origin top-left)",
        "- tools: {tools}",
        f"- model-call budget: {MAX_TURNS} calls for this question, shared by your turns and any sub-agent calls "
        "(a reply without a tool call ends the task; its last \\boxed{} is your answer)"])


def _task_dir(out: Path, rows: list[dict], images: dict[str, Path], splits: dict[str, list[str]]) -> None:
    """A hermit task: data/tasks.jsonl, data/splits/*.txt, images/, and this directory's agent, judges, task-info."""
    from PIL import Image
    shutil.rmtree(out / "data", ignore_errors=True)
    (out / "data" / "splits").mkdir(parents=True)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for name, src in images.items():
        shutil.copyfile(src, out / "images" / name)
    for row in rows:
        with Image.open(out / "images" / row["image"]) as im:
            row.update(width=im.size[0], height=im.size[1])
        row["contract"] = contract(row["width"], row["height"])
    (out / "data" / "tasks.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for split, ids in splits.items():
        (out / "data" / "splits" / f"{split}.txt").write_text("".join(i + "\n" for i in ids))
    for part in ("agent", "task-info"):
        shutil.copytree(HERE / "task" / part, out / part, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    for judge in ("judge.py", "judge_record.py"):
        shutil.copyfile(HERE / "task" / judge, out / judge)


def prepare(out: Path, hermit: Path, limit: int | None = None) -> None:
    """The search's task (the 14 selection questions: ``train`` = each once, ``search`` = each x 2 passes; no answers)
    and the starting adapters (hermit's templates with ADAPTER.md = our seed's system prompt). ``limit``: the first
    few questions only, for a smoke test."""
    sys.path.insert(0, str(Path(os.environ.get("EVH_SRC") or REPO / "src")))
    from inner.tasks.babyvision import BabyVisionTask, split
    selection = split("paper_selection")
    assert len(selection) == 14, selection
    selection = selection[:limit] if limit else selection
    rows, images = [], {}
    for bv_id in selection:
        t = BabyVisionTask(bv_id)
        name = f"{bv_id}{t.question.image.suffix.lower()}"
        images[name] = t.question.image
        public = {"bv_id": bv_id, "subtype": t.subtype, "image": name, "question": t.text}
        rows.append({"id": f"bv{bv_id}", **public})
        rows += [{"id": f"bv{bv_id}_p{p}", **public} for p in range(1, PASSES + 1)]
    _task_dir(out, rows, images, {"train": [f"bv{i}" for i in selection],
                                  "search": [f"bv{i}_p{p}" for p in range(1, PASSES + 1) for i in selection]})
    (out / "data" / "search_size").write_text(f"{len(selection) * PASSES}\n")
    seed = (REPO / "src" / "inner" / "harness" / "system.md").read_text()
    for _, folder, template in METHODS.values():
        shutil.rmtree(out / folder, ignore_errors=True)
        shutil.copytree(hermit / "hermit" / "adapter" / "templates" / template, out / folder,
                        ignore=shutil.ignore_patterns("__pycache__"))
        (out / folder / "ADAPTER.md").write_text(seed)
    print(f"task: {len(rows)} rows (train {len(selection)}, search {len(selection) * PASSES}), seeds -> {out}")


def config(method: str, task: Path, run: Path, base_url: str, rounds: int | None, rollouts: int | None, *,
           eval_task: Path | None = None) -> dict:
    """The run's hermit config. Meta-Harness: ``rounds`` proposal rounds of k candidates, each evaluated in a step of its
    own on the search rows (1 + rounds x k steps); GEPA: ``rounds`` epochs over the training questions. Without
    ``rounds`` the length follows from the rollout budget: Meta-Harness's from the candidates it pays for, GEPA runs
    until it."""
    template, seed, _ = METHODS[method]
    where = eval_task or task
    k = 4
    search = int((task / "data" / "search_size").read_text())
    if rounds is None:
        rounds = math.ceil((max(2, rollouts // search) - 1) / k) if method == "mha" else None
    data = ({"tasks": f"{where}/data/tasks.jsonl", "train": f"{where}/data/splits/test.txt",
             "test": f"{where}/data/splits/test.txt"} if eval_task else
            {"tasks": f"{task}/data/tasks.jsonl", "train": f"{task}/data/splits/train.txt",
             "val": f"{task}/data/splits/search.txt", "step_size": 3, "shuffle_seed": 0} if method == "gepa" else
            {"tasks": f"{task}/data/tasks.jsonl", "train": f"{task}/data/splits/search.txt",
             "step_size": search, "shuffle": False})
    evolver = ({"name": "gepa", "params": {"max_tokens": 64000}} if method == "gepa" else
               {"name": "meta_harness_adapter", "params": {"backend": "codex", "model": "gateway/bv-proposer",
                                                            "args": ["-c", 'model_reasoning_effort="xhigh"'],
                                                            "home": [], "k": k, "max_rounds": rounds}})
    return {
        "backends": {"gateway": {"base_url": base_url, "api_key_env": "HERMIT_GATEWAY_TOKEN",
                                 "apis": ["chat", "responses"]}},
        "model": "gateway/bv-executor",
        "data": data,
        "task_info": f"{task}/task-info",
        "agent": {"name": f"{where}/agent/bv_agent.py:BabyVisionAgent", "concurrency": 16,
                  "params": {"model": {"model": "gateway/bv-executor", "timeout": 3600}, "prompt": "{context}",
                             "user": "{question}\n\n{contract}", "max_turns": MAX_TURNS, "max_tokens": 64000}},
        "judge": {"path": f"{where}/{'judge_record.py' if eval_task else 'judge.py'}"},
        "template": template,
        "start_from": f"{task}/{seed}",
        "evolver": evolver,
        "llm": {"model": "gateway/bv-proposer", "timeout": 3600},
        "environment": {"read": [f"{where}/agent", f"{where}/images"]},
        "sandbox": {"enforce": "best_effort"},        # no bubblewrap in the job's container, which is the sandbox
        "trainer": {"run_name": f"bv-{method}", "output_dir": f"{run}/runs", "tree_dir": f"{run}/trees/bv-{method}",
                    "epochs": (rounds or 1000) if method == "gepa" else 1 + rounds * k,
                    "budget": {"rollouts": rollouts, "hours": 72}, "call_timeout_min": 180},
        "eval": {"repeats": 1},
    }


def _hermit(args: list[str], gateway: Path, tag: str) -> int:
    sys.path.insert(0, str(HERE.parent))
    import offline                                          # the gateway is the only host the run reaches
    env = dict(os.environ, HERMIT_GATEWAY=str(gateway), HERMIT_TAG=tag,
               HERMIT_GATEWAY_TOKEN=(gateway / "token").read_text().strip(), **offline.no_internet(gateway))
    cmd = [sys.executable, "-m", "hermit", *args]
    print("===", " ".join(cmd), flush=True)
    return subprocess.call(cmd, env=env)


def train(method: str, task: Path, run: Path, gateway: Path, rounds: int | None, rollouts: int | None) -> int:
    import yaml
    run.mkdir(parents=True, exist_ok=True)
    base_url = (gateway / "addr").read_text().strip() + f"/t/{method}/v1"
    (run / "run.yaml").write_text(yaml.safe_dump(config(method, task, run, base_url, rounds, rollouts), sort_keys=False))
    (run / "method").write_text(method)
    return _hermit(["train", "--config", str(run / "run.yaml")], gateway, method)


def final(task: Path, run: Path, gateway: Path, stage: Path) -> int:
    """The final adapter on the exported questions: one row per (question, pass), scored afterwards."""
    import yaml
    method = (run / "method").read_text().strip()
    qs = [json.loads(line) for line in (stage / "questions.jsonl").read_text().splitlines()]
    rows = [{"id": f"s{q['seed']}", "bv_id": q["task_id"], "subtype": q["subtype"],
             "image": Path(q["image"]).name, "question": q["text"]} for q in qs]
    out = stage / "hermit_task"
    _task_dir(out, rows, {Path(q["image"]).name: stage / q["image"] for q in qs}, {"test": [r["id"] for r in rows]})
    base_url = (gateway / "addr").read_text().strip() + f"/t/{method}-final/v1"
    cfg = config(method, task, run, base_url, None, 10 ** 9, eval_task=out)
    (stage / "hermit_eval.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    rc = _hermit(["eval", "--config", str(stage / "hermit_eval.yaml"), "--adapter", "final"], gateway,
                 f"{method}-final")
    results = Path(cfg["trainer"]["output_dir"]) / cfg["trainer"]["run_name"] / "eval" / "final" / "results.jsonl"
    if not results.exists():
        print(f"no results at {results}", flush=True)
        return rc or 1
    with (stage / "out.jsonl").open("w") as f:
        for line in results.read_text().splitlines():
            r = json.loads(line)
            calls = 0
            if r.get("log") and Path(r["log"]).is_file():
                messages = json.loads(Path(r["log"]).read_text()).get("messages") or []
                calls = sum(1 for m in messages if m.get("role") == "assistant")
            failed = r.get("status") != "ok"
            transport = failed and bool(TRANSPORT.search(str(r.get("error"))))
            f.write(json.dumps({"seed": int(r["id"][1:]), "final_text": r.get("output"), "model_calls": calls,
                                "error": str(r.get("error"))[:500] if transport else None,
                                "extra": {"status": r.get("status"),
                                          "harness_error": str(r.get("error"))[:500] if failed and not transport
                                          else None}}) + "\n")
    shutil.copyfile(results, stage / "hermit_results.jsonl")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hermit", type=Path, default=HERMIT)
    p.add_argument("--limit", type=int, help="the first N selection questions only (a smoke test)")
    t = sub.add_parser("train")
    t.add_argument("--method", choices=sorted(METHODS), required=True)
    t.add_argument("--task", type=Path, required=True)
    t.add_argument("--run", type=Path, required=True)
    t.add_argument("--gateway", type=Path, required=True, help="the gateway's directory: addr, token")
    t.add_argument("--rounds", type=int, help="rounds of the search (Table 4: 3)")
    t.add_argument("--rollouts", type=int, help="a rollout budget as well, or instead")
    e = sub.add_parser("export")
    e.add_argument("--split", required=True)
    e.add_argument("--passes", type=int, required=True)
    e.add_argument("--stage", type=Path, required=True)
    f = sub.add_parser("final")
    f.add_argument("--task", type=Path, required=True)
    f.add_argument("--run", type=Path, required=True)
    f.add_argument("--gateway", type=Path, required=True)
    f.add_argument("--stage", type=Path, required=True)
    c = sub.add_parser("collect")
    c.add_argument("--stage", type=Path, required=True)
    c.add_argument("--tag", required=True)
    c.add_argument("--method", choices=sorted(METHODS), required=True)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.out.resolve(), a.hermit.resolve(), a.limit)
        return 0
    if a.cmd == "train":
        if a.rounds is None and a.rollouts is None:
            ap.error("give --rounds, --rollouts or both")
        return train(a.method, a.task.resolve(), a.run.resolve(), a.gateway.resolve(), a.rounds, a.rollouts)
    if a.cmd == "final":
        return final(a.task.resolve(), a.run.resolve(), a.gateway.resolve(), a.stage.resolve())
    sys.path.insert(0, str(HERE.parents[1]))                # scripts/paper: bv_common
    import bv_common
    if a.cmd == "export":
        print(f"exported {len(bv_common.export(a.split, a.passes, a.stage))} questions to {a.stage}")
    else:
        name = {"gepa": "GEPA", "mha": "Meta-Harness"}[a.method]
        print(bv_common.collect(a.stage, a.tag, system=name, meta={"by": "hermit 84afde7"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
