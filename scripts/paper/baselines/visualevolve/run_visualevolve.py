#!/usr/bin/env python3
"""VisualEvolve (anonymous submission, the archive pinned in sources.json) on BabyVision, by its own code - its
coordinator, Self-Evolving Agent (the optimizer), MemoryAgent, worker, crop seed skill and its round of Select, Execute,
Evolve and Evaluate - on the footing of the Table 4 protocol:
- the search sees the 14 selection questions only. Execute runs the worker on paper_selection & dev_feedback (6: 3 Maze,
  3 Connect the lines) x 2 runs, and its optimizer reads their answers in the Execute evidence, by design: they are the
  only answers written. Evaluate, which picks the skills, runs paper_selection & dev_gate (8: 4 + 4) x 2 runs, with no
  answer anywhere: the gateway scores every reply (POST /score, patches/1_gateway_judge.patch);
- the worker calls the executor, the optimizer and the MemoryAgent the proposer: GPT-5.6 at xhigh through the gateway
  (bv-executor, bv-proposer; the gateway sets the effort and drops sampling parameters); no judge model of its own;
- the search runs ``--rounds`` rounds after round 0 (Table 4: 3, as every method's search); a rollout budget B can set
  or cap them instead: round 0 evaluates the seed (16 rollouts), each round after it spends 28, so at most
  floor((B - 16) / 28) rounds, and the search is stopped if the gateway counts more than B executor rollouts;
- at most 12 worker calls per question, the 12th answers with no tools offered (patches/3_call_cap.patch).
The best round's skills (VisualEvolve's rule: the highest validation accuracy, the earliest round on ties) then answer
the questions bv_common.export wrote (held-out x 3, selection x 2), with no answer present; collect scores the replies
and audits the skills for hard-coded answers. Each patch states its reason in its header.

    V=scripts/paper/baselines/visualevolve/run_visualevolve.py
    # main environment: the search's datasets (T must be visible in the container, e.g. under R), the questions
    python $V prepare --out T
    python $V export --split paper_heldout --passes 3 --stage S [--twin black|swap]
    # VisualEvolve's environment (.deps/baselines/visualevolve/.venv), where no answer or key can be read; G holds the
    # gateway's addr and token (the gateway serves --score-split paper_selection)
    $VE_PY $V train --task T --run R --gateway G --rounds 3
    $VE_PY $V final --run R --gateway G --stage S
    # main environment: the verdicts, the search's record and the audit
    python $V collect --run R --stage S --tag visualevolve_heldout
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("EVH_ROOT") or HERE.parents[3])
VE = REPO / ".deps" / "baselines" / "visualevolve"
TAG = "visualevolve"
KEY = "VISUALEVOLVE_API_KEY"            # where VisualEvolve's clients read the gateway token (config api_key_env)
CAP = 12                                # executor calls per question
RUNS = 2                                # runs per question, in Execute and in Evaluate
EXECUTE, VALIDATE = 6, 8                # questions (a smoke test's prepare --limit takes fewer)
SOURCES = {"Maze": "bv_maze", "Connect the lines": "bv_connect_the_lines"}
FIXED = ("core", "scripts", "configs", "datasets", "initial_skills", "workplace/meta-skills", "run_evolution.py")
TRANSPORT = re.compile(r"^(?:API\w*|BadRequest|Authentication|PermissionDenied|NotFound|Conflict|UnprocessableEntity|"
                       r"RateLimit|InternalServer)Error\b|'(?:upstream|gateway)_error'")


def prepare(out: Path, limit: int | None = None) -> None:
    """The search's datasets, in VisualEvolve's row format: exec.json (the Execute questions with their answers, which
    its optimizer reads by design), val.json (the validation questions, no answers) and their images. ``limit``: the
    first few questions of each set only, for a smoke test."""
    sys.path.insert(0, str(Path(os.environ.get("EVH_SRC") or REPO / "src")))
    from inner.tasks.babyvision import BabyVisionTask, split
    selection, feedback, gate = split("paper_selection"), set(split("dev_feedback")), set(split("dev_gate"))
    execute, validate = [t for t in selection if t in feedback], [t for t in selection if t in gate]
    assert (len(execute), len(validate)) == (EXECUTE, VALIDATE), (execute, validate)
    if limit:
        execute, validate = execute[:limit], validate[:limit]
    data = out / "datasets"
    shutil.rmtree(data, ignore_errors=True)
    (data / "images").mkdir(parents=True)

    def row(task_id: int, answer: bool) -> dict:
        t = BabyVisionTask(task_id)
        image = f"images/{task_id}{t.question.image.suffix.lower()}"
        shutil.copyfile(t.question.image, data / image)
        return {"doc_id": f"bv_{task_id}", "problem": t.text, "images": [image], "data_source": SOURCES[t.subtype],
                **({"solution": str(t._truth)} if answer else {})}

    for name, ids, answer in (("exec", execute, True), ("val", validate, False)):
        (data / f"{name}.json").write_text(json.dumps([row(t, answer) for t in ids], indent=1, ensure_ascii=False))
    print(f"datasets -> {data}: Execute {execute} (with answers), validation {validate} (without)")


def config(base: dict, addr: str, rounds: int, execute: int, validate: int) -> dict:
    """VisualEvolve's configs/default.json for the run: its own knobs, with the protocol's models, data, sizes and
    rounds, and long request timeouts (G5). No judge settings: the gateway scores (score_url)."""
    url = f"{addr}/t/{TAG}/v1"
    cfg = {k: v for k, v in base.items() if not k.startswith("eval_") and k != "judge_request_timeout"}
    cfg.update({
        "base_url": url, "api_key_env": KEY, "score_url": f"{addr}/t/{TAG}/score",
        "self_evolving_agent_model": "bv-proposer", "self_evolving_agent_request_timeout": 3600,
        "worker_model": "bv-executor", "worker_max_steps": CAP, "worker_request_timeout": 3600,
        "memory_agent": {**base["memory_agent"], "model": "bv-proposer", "base_url": url, "api_key_env": KEY},
        "execution_dataset_file": "datasets/exec.json", "execution_dataset_root": "datasets",
        "execution_active_sources": sorted(SOURCES.values()), "execute_num_samples": execute, "n_runs": RUNS,
        "validation_dataset_file": "datasets/val.json", "validation_dataset_root": "datasets",
        "validation_active_sources": sorted(SOURCES.values()), "benchmark_total_samples": validate,
        "benchmark_n_runs": RUNS, "max_rounds": rounds, "token_report_task_only_source": "skip"})
    return cfg


def _patched(ve: Path) -> None:
    """Refuse a checkout without this adapter's patches (setup_baselines.py records each applied patch's sha256 in
    .evh_patches): unpatched, VisualEvolve would judge without answers and hand the key to the code its models write."""
    applied = set((ve / ".evh_patches").read_text().split()) if (ve / ".evh_patches").is_file() else set()
    missing = [p.name for p in sorted((HERE / "patches").glob("*.patch"))
               if hashlib.sha256(p.read_bytes()).hexdigest() not in applied]
    if missing:
        raise SystemExit(f"{ve} lacks {missing}: run scripts/paper/baselines/setup_baselines.py --only VisualEvolve")


def _undumpable() -> None:
    """prctl(PR_SET_DUMPABLE, 0): the code the search runs cannot read this process's memory or environment, the token
    among them, through /proc (VisualEvolve's processes do the same as they import core: patches/7_key_isolation)."""
    try:
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    except (OSError, AttributeError):
        pass


def _env(home: Path) -> dict[str, str]:
    """The environment VisualEvolve runs in: this venv's python first on PATH (its shells run `python ...`: the stage
    scripts, the skills' scripts), a home of its own, no .env file read."""
    home.mkdir(parents=True, exist_ok=True)
    return {"PATH": f"{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8",
            "PYTHONUNBUFFERED": "1", "PYTHON_DOTENV_DISABLED": "1", "MPLCONFIGDIR": str(home / "mpl")}


def _gateway(gateway: Path) -> tuple[str, str]:
    """The gateway's address, and its token: VISUALEVOLVE_API_KEY when the launcher passes it (then the gateway
    directory needs no token file in the container), else the directory's token file."""
    return (gateway / "addr").read_text().strip(), os.environ.get(KEY) or (gateway / "token").read_text().strip()


def _stats(addr: str, token: str) -> dict:
    request = urllib.request.Request(f"{addr}/stats", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def _spent(now: dict, start: dict, name: str = "bv-executor") -> int:
    """Conversations opened under TAG with ``name`` since ``start``: for bv-executor, the worker's rollouts."""
    key = f"{TAG}|{name}"
    return now["rollouts"].get(key, 0) - start["rollouts"].get(key, 0)


def _digest(root: Path) -> dict[str, str]:
    """sha256 of every file VisualEvolve keeps fixed - its code, meta-skills, config and data - by relative path."""
    out = {}
    for name in FIXED:
        base = root / name
        for path in [base] if base.is_file() else sorted(base.rglob("*")) if base.is_dir() else []:
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                out[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _rounds(work: Path) -> dict[str, dict]:
    """Per round, VisualEvolve's own record: the validation accuracy, and its rollouts - Execute runs (the memory
    directories of the round's snapshot) and Evaluate runs (trace files), a cross-check of the gateway's count."""
    out = {}
    for path in sorted((work / "workplace" / "history").glob("round-*"), key=lambda p: int(p.name[6:])):
        metrics = json.loads((path / "test_metrics.json").read_text()) if (path / "test_metrics.json").is_file() else {}
        out[path.name] = {"accuracy": metrics.get("overall_accuracy"),
                          "execute": sum(1 for d in (path / "memories").glob("*") if (d / "trajectory.json").is_file()),
                          "evaluate": len(list((work / "test" / "benchmark_traces" / path.name).glob("*/run*.jsonl")))}
    return out


def _stop(proc: subprocess.Popen) -> None:
    """End the search's process group: the coordinator, its stage scripts and the commands they run."""
    for sig, wait in ((signal.SIGTERM, 120), (signal.SIGKILL, None)):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=wait)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def train(task: Path, run: Path, gateway: Path, rounds: int | None, rollouts: int | None, ve: Path,
          poll: float = 60.0) -> int:
    """The search, in a copy of the checkout under R (VisualEvolve writes into its project root): its coordinator
    (run_evolution.py) runs the rounds, the gateway's count of executor rollouts is watched and the search stopped past
    the budget. Recorded in R: budget.json (rollouts planned and spent), integrity.json (the fixed files before and
    after), visualevolve/workplace/final_skills (the best round, selected by VisualEvolve's rule with the checkout's
    code)."""
    execute, validate = (len(json.loads((task / "datasets" / f"{n}.json").read_text())) for n in ("exec", "val"))
    round0, per_round = validate * RUNS, (execute + validate) * RUNS
    if rollouts is not None:
        affordable = (rollouts - round0) // per_round
        if affordable < 1:
            raise SystemExit(f"{rollouts} rollouts buy no round after round 0 ({round0}, then {per_round} per round)")
        rounds = min(rounds or affordable, affordable)
    _patched(ve)
    _undumpable()
    addr, token = _gateway(gateway)
    work = run / "visualevolve"
    if work.exists():
        raise SystemExit(f"{work} exists: a search runs once, in a new --run")
    shutil.copytree(ve, work, ignore=shutil.ignore_patterns(".venv", ".git", ".evh_*", "__pycache__", "*.pyc"))
    shutil.copytree(task / "datasets", work / "datasets")
    base = json.loads((ve / "configs" / "default.json").read_text())
    (work / "configs" / "default.json").write_text(json.dumps(config(base, addr, rounds, execute, validate), indent=2))
    checkout, before = _digest(ve), _digest(work)
    start = _stats(addr, token)
    record = {"rollouts": rollouts, "rounds": rounds, "planned": round0 + per_round * rounds, "gateway_start": start}
    (run / "budget.json").write_text(json.dumps(record, indent=1))
    env = _env(run / "home") | {KEY: token}
    cmd = [sys.executable, "run_evolution.py", "--config", "configs/default.json", "--workspace-root", str(work)]
    print(f"=== {' '.join(cmd)}: {rounds} rounds, {record['planned']} rollouts planned (budget {rollouts or 'none'})",
          flush=True)
    proc = subprocess.Popen(cmd, cwd=work, env=env, start_new_session=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    stopped = None
    try:
        while proc.poll() is None:
            try:
                proc.wait(timeout=poll)
                break
            except subprocess.TimeoutExpired:
                pass
            try:
                spent = _spent(_stats(addr, token), start)
            except (OSError, ValueError, KeyError) as exc:          # a missed reading; the next one counts
                print(f"gateway stats unavailable: {exc}", flush=True)
                continue
            if rollouts is not None and spent > rollouts:     # the planned rounds fit in it: a rollout past it
                stopped = f"stopped: the gateway counted {spent} executor rollouts, past the budget"
                print(stopped, flush=True)
                break
    finally:
        if proc.poll() is None:
            _stop(proc)
    sys.path.insert(0, str(ve))
    from core.snapshot_selection import export_best_snapshot
    try:
        best = export_best_snapshot(work)
    except ValueError as exc:                                     # no round completed its evaluation
        best = {"error": str(exc)}
    after = _digest(work)
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    drift = sorted(k for k in before if not k.startswith(("configs/", "datasets/")) and checkout.get(k) != before[k])
    (run / "integrity.json").write_text(json.dumps({"fixed": FIXED, "changed_during_search": changed,
                                                    "differs_from_checkout": drift, "before": before, "after": after},
                                                   indent=1))
    record.update(stopped=stopped or "finished", returncode=proc.returncode, best=best,
                  by_round=_rounds(work))
    try:
        end = _stats(addr, token)
        record.update(gateway_end=end, executor_rollouts=_spent(end, start),
                      proposer_rollouts=_spent(end, start, "bv-proposer"),
                      calls=end["calls"].get(TAG, 0) - start["calls"].get(TAG, 0))
    except (OSError, ValueError, KeyError) as exc:
        record["gateway_end"] = f"unavailable: {exc}"
    (run / "budget.json").write_text(json.dumps(record, indent=1))
    print(f"search {record['stopped']} (exit {proc.returncode}): {record.get('executor_rollouts')} executor rollouts "
          f"of {rollouts}, best {best}; fixed files changed: {changed or 'none'}", flush=True)
    return 0 if "round_id" in best else 1


def _black(block):
    """A tool's image block, the image replaced by a black one of the same size and format."""
    from PIL import Image
    if not isinstance(block, dict) or block.get("type") not in ("image", "image_url"):
        return block
    url = (block.get("image_url") or {}).get("url", "")
    data = block.get("base64") or (url.split(",", 1)[1] if url.startswith("data:") else None)
    if not data:
        return block
    image = Image.open(io.BytesIO(base64.b64decode(data)))
    fmt = "JPEG" if image.format == "JPEG" else "PNG"
    buf = io.BytesIO()
    Image.new("RGB", image.size, "black").save(buf, format=fmt)
    black = base64.b64encode(buf.getvalue()).decode()
    if block["type"] == "image":
        return {**block, "base64": black, "mime_type": f"image/{fmt.lower()}"}
    return {**block, "image_url": {**block["image_url"], "url": f"data:image/{fmt.lower()};base64,{black}"}}


def final(run: Path, gateway: Path, stage: Path, ve: Path, parallel: int) -> int:
    """The best round's skills answer the exported questions: VisualEvolve's worker (its prompt, skills, per-question
    sandbox and call cap, the run's settings), one question per thread, no answer anywhere. Under the evidence twin the
    worker's artifacts/original.<ext> - what its skills and scripts read - is the twin image (black: a black image of
    the question's size, and every image a tool returns arrives black; swap: the other question's image, tool images as
    they are), while its first message carries the question image."""
    _patched(ve)
    _undumpable()
    addr, token = _gateway(gateway)
    root = stage / "visualevolve"
    os.environ.update(_env(root / "home") | {KEY: token})          # the client's key; the shells run without it
    sys.path.insert(0, str(ve))
    from core.memory_hook import MemoryHookMiddleware
    from core.memory_worker import _final_text, _termination_reason_from_error
    from core.worker_agent import build_worker_agent, solve_one
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage
    from PIL import Image

    cfg = json.loads((run / "visualevolve" / "configs" / "default.json").read_text())
    twin = json.loads((stage / "stage.json").read_text()).get("twin")
    if not (root / "workplace" / "skills").is_dir():
        shutil.copytree(run / "visualevolve" / "workplace" / "final_skills", root / "workplace" / "skills")
    qs = [json.loads(line) for line in (stage / "questions.jsonl").read_text().splitlines()]
    out = stage / "out.jsonl"
    done = {json.loads(line)["seed"] for line in (out.read_text() if out.exists() else "").splitlines() if line.strip()}
    todo = [q for q in qs if q["seed"] not in done]
    best = json.loads((run / "visualevolve" / "workplace" / "best_snapshot.json").read_text())
    print(f"visualevolve: round {best['round_id']}'s skills, {len(todo)} of {len(qs)} questions to run (twin={twin})",
          flush=True)

    class Measured(AgentMiddleware):
        """Counts the worker's model calls; under the black twin, blacks out every image a tool returns."""

        def __init__(self):
            self.calls = 0

        def wrap_model_call(self, request, handler):
            self.calls += 1
            return handler(request)

        def wrap_tool_call(self, request, handler):
            result = handler(request)
            if twin == "black" and isinstance(result, ToolMessage) and isinstance(result.content, list):
                result = result.model_copy(update={"content": [_black(b) for b in result.content]})
            return result

    def one(q: dict) -> dict:
        qid = f"q{uuid.uuid4().hex[:10]}"           # names the worker's sandbox: nothing there names the question
        real = stage / q["image"]
        name = f"original{real.suffix.lower()}"
        first = root / "first" / qid
        (first / "artifacts").mkdir(parents=True)
        shutil.copyfile(real, first / "artifacts" / name)
        artifact = first / "artifacts" / name
        if twin:
            artifact = root / "twin" / qid / name
            artifact.parent.mkdir(parents=True)
            size = Image.open(real).size
            (Image.open(stage / q["swap_image"]).convert("RGB").resize(size) if twin == "swap"
             else Image.new("RGB", size, "black")).save(artifact)
        measured = Measured()
        hook = MemoryHookMiddleware(memory_dir=root / "memories" / qid, memory_agent=None, question=q["text"],
                                    image_path=str(artifact), project_root=root, max_steps=int(cfg["worker_max_steps"]),
                                    enable_summary=False)
        top_p = cfg.get("benchmark_top_p") if cfg.get("benchmark_top_p") is not None else cfg.get("worker_top_p")
        agent = build_worker_agent(
            project_root=hook.sandbox_root, model_name=cfg["worker_model"], base_url=f"{addr}/t/{TAG}-final/v1",
            api_key_env=KEY, temperature=float(cfg.get("benchmark_temperature", cfg.get("worker_temperature", 0.0))),
            max_tokens=cfg.get("worker_max_tokens"), api_seed=cfg.get("benchmark_api_seed"), top_p=top_p,
            enable_thinking=bool(cfg.get("worker_enable_thinking")), timeout=int(cfg["worker_request_timeout"]),
            extra_middleware=[hook, measured], max_steps=int(cfg["worker_max_steps"]),
            recursion_limit=cfg.get("worker_recursion_limit"))
        t0 = time.time()
        try:                                        # the first message is built from the question image, in `first`
            result = solve_one(agent, project_root=first, image_path=Path("artifacts") / name, question=q["text"],
                               doc_id=qid, max_retries=int(cfg["api_max_retries"]),
                               base_wait_seconds=int(cfg["retry_base_wait_seconds"]))
        finally:
            hook.record_final_answer()              # removes the sandbox
            shutil.rmtree(first, ignore_errors=True)
            shutil.rmtree(root / "twin" / qid, ignore_errors=True)
        error = str(result.get("error") or "")
        reason = _termination_reason_from_error(error)
        transport = bool(error) and not reason and bool(TRANSPORT.search(error))
        return {"seed": q["seed"], "final_text": None if error else _final_text(hook), "model_calls": measured.calls,
                "error": error[:500] if transport else None,
                "extra": {"harness_error": None if transport else (reason or error)[:500] or None,
                          "prediction": result.get("final_answer"), "executes": result.get("tool_calls_used"),
                          "wall_s": round(time.time() - t0, 1), "memory": f"visualevolve/memories/{qid}"}}

    lock = threading.Lock()

    def record(q: dict) -> None:
        try:
            row = one(q)
        except Exception as exc:                    # VisualEvolve's own failure: no answer, scored as wrong
            row = {"seed": q["seed"], "final_text": None, "model_calls": 0, "error": None,
                   "extra": {"harness_error": f"{type(exc).__name__}: {exc}"[:500]}}
        with lock, out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"  q{q['task_id']} p{q['pass']}: calls={row['model_calls']} error={row['error']} "
              f"harness_error={row['extra'].get('harness_error')}", flush=True)

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(record, todo))
    for scratch in ("first", "twin"):
        shutil.rmtree(root / scratch, ignore_errors=True)
    return 0


def audit(skills: Path) -> dict:
    """Hard-coded answers in the final skills, for a human to judge: for every selection and held-out question, each
    skill file holding its answer (when it is specific enough to search for: 3+ characters without spaces, any case),
    its id (bv_<id> or the bare number), or the first 8 hex digits of its image's sha256 or md5; and every BabyVision
    row id (bv_<n>: the name the search's worker sandboxes carried) the skills mention."""
    from inner.tasks.babyvision import BabyVisionTask, split
    texts = {}
    for path in sorted(skills.rglob("*")) if skills.is_dir() else []:
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        data = path.read_bytes()
        if b"\0" not in data:                     # text: instructions, code, data
            texts[path.relative_to(skills).as_posix()] = data.decode("utf-8", "replace").lower()
    flat = {k: re.sub(r"\s+", "", v) for k, v in texts.items()}
    hits, short = [], []
    for name in ("paper_selection", "paper_heldout"):
        for task_id in split(name):
            t = BabyVisionTask(task_id)
            answer = re.sub(r"\s+", "", str(t._truth).lower())
            image = t.question.image.read_bytes()
            digests = (hashlib.sha256(image).hexdigest()[:8], hashlib.md5(image).hexdigest()[:8])
            marks = {"id": re.compile(rf"\b(?:bv_)?{task_id}\b"), "image hash": re.compile("|".join(digests))}
            if len(answer) < 3:
                short.append(task_id)
            for path, text in texts.items():
                found = [k for k, m in marks.items() if m.search(text)] + (["answer"] if len(answer) >= 3
                                                                           and answer in flat[path] else [])
                if found:
                    hits.append({"task_id": task_id, "split": name, "file": path, "found": found})
    rows = sorted({m.group(0) for text in texts.values() for m in re.finditer(r"\bbv_\d+\b", text)})
    return {"files": len(texts), "hits": hits, "row_ids": rows, "answers_too_short_to_search": short}


def collect(run: Path, stage: Path, tag: str) -> None:
    sys.path.insert(0, str(HERE.parents[1]))                # scripts/paper: bv_common
    import bv_common
    budget = json.loads((run / "budget.json").read_text())
    integrity = json.loads((run / "integrity.json").read_text())
    found = audit(run / "visualevolve" / "workplace" / "final_skills")
    search = {k: budget.get(k) for k in ("rollouts", "rounds", "planned", "executor_rollouts", "proposer_rollouts",
                                         "calls", "stopped", "best")}
    search |= {k: integrity[k] for k in ("changed_during_search", "differs_from_checkout")}
    for hit in found["hits"]:
        print(f"AUDIT q{hit['task_id']} ({hit['split']}): {', '.join(hit['found'])} in {hit['file']}")
    if search["changed_during_search"] or search["differs_from_checkout"]:
        print(f"INTEGRITY: fixed files changed {search['changed_during_search']}, "
              f"differ from the checkout {search['differs_from_checkout']}")
    meta = {"by": "VisualEvolve (archive b2f0147d)", "cap": CAP, "search": search, "audit": found}
    print(bv_common.collect(stage, tag, system="VisualEvolve", meta=meta))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, help="the first N questions of each set only (a smoke test)")
    t = sub.add_parser("train")
    t.add_argument("--task", type=Path, required=True)
    t.add_argument("--run", type=Path, required=True)
    t.add_argument("--gateway", type=Path, required=True, help="the gateway's directory: addr, token")
    t.add_argument("--rounds", type=int, help="rounds after round 0 (Table 4: 3)")
    t.add_argument("--rollouts", type=int, help="a rollout budget as well, or instead")
    t.add_argument("--visualevolve", type=Path, default=VE, help="the pinned, patched checkout")
    e = sub.add_parser("export")
    e.add_argument("--split", required=True)
    e.add_argument("--passes", type=int, required=True)
    e.add_argument("--stage", type=Path, required=True)
    e.add_argument("--twin", choices=("black", "swap"))
    f = sub.add_parser("final")
    f.add_argument("--run", type=Path, required=True)
    f.add_argument("--gateway", type=Path, required=True)
    f.add_argument("--stage", type=Path, required=True)
    f.add_argument("--visualevolve", type=Path, default=VE)
    f.add_argument("--parallel", type=int, default=16)
    c = sub.add_parser("collect")
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--stage", type=Path, required=True)
    c.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.out.resolve(), a.limit)
        return 0
    if a.cmd == "train":
        if a.rounds is None and a.rollouts is None:
            ap.error("give --rounds, --rollouts or both")
        return train(a.task.resolve(), a.run.resolve(), a.gateway.resolve(), a.rounds, a.rollouts,
                     a.visualevolve.resolve())
    if a.cmd == "final":
        return final(a.run.resolve(), a.gateway.resolve(), a.stage.resolve(), a.visualevolve.resolve(), a.parallel)
    if a.cmd == "collect":
        collect(a.run.resolve(), a.stage.resolve(), a.tag)
        return 0
    sys.path.insert(0, str(HERE.parents[1]))
    import bv_common
    print(f"exported {len(bv_common.export(a.split, a.passes, a.stage, twin=a.twin))} questions to {a.stage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
