#!/usr/bin/env python3
"""PyVision (Zhao et al., 2025) on BabyVision, by its own code: the official prompt, message format, code executor and
reply parsing (``inference_engine/vis_inference_demo_gpt.py`` at the pinned commit), driven by a copy of its loop
(``evaluate_single_data``) with the turn cap every Table 4 method has.

    # 1. the questions, in the main environment (no answer leaves it)
    python scripts/paper/baselines/pyvision/run_pyvision.py export --split paper_heldout --passes 3 --stage S [--twin black]
    # 2. PyVision, in its own environment, calling the executor through the gateway (its directory G: addr, token)
    .deps/baselines/pyvision/.venv/bin/python scripts/paper/baselines/pyvision/run_pyvision.py run --stage S --gateway G
    # 3. the verdicts, in the main environment: S/out.jsonl -> <campaign>/measurements/<tag>.json
    python scripts/paper/baselines/pyvision/run_pyvision.py collect --stage S --tag pyvision_heldout

What differs from the official run, as for every Table 4 method:
- at most 12 model calls per question: the 12th is told to answer (our runtime's ANSWER_NUDGE) and its reply is final,
  its code not run (the official loop has no cap);
- the executor is called with our runtime's settings (the gateway): PyVision's temperature 0.6, top_p and 10000-token
  cap are not sent, and its stop sequence ``</code>`` is applied to the reply (the endpoint takes no ``stop``);
- a transport failure marks the question crashed, not wrong, as in our runtime (the official loop has no retries).
Kept as they are: the prompt (it asks for ``\\boxed{'...'}``), the 400-character clip of the code's output, the 20 s code
timeout, figures labelled image/jpeg, and every image kept in context.

Under the evidence twin (``export --twin``) the code sees, instead of ``image_clue_0``, a black image of its size (black)
or the other question's image EVH's twin uses (swap), and under black its figures arrive black; the question image in
the prompt is the task and stays. Step 2 imports nothing of this repository and reads nothing outside the stage
directory and the PyVision checkout: it is meant to run where the answers and keys are out of reach.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("EVH_ROOT") or HERE.parents[3])
PV_DEFAULT = REPO / ".deps" / "baselines" / "pyvision"
ANSWER_NUDGE = ("Stop using tools and answer now, using the evidence you already have. "
                "Give your final answer in \\boxed{} format.")          # inner.runtime.qa.ANSWER_NUDGE, verbatim


class TransportError(RuntimeError):
    """The endpoint gave no reply: the question is crashed, not answered."""


class Client:
    """``openai.OpenAI`` as PyVision's ``call_chatgpt_api`` uses it, counting the calls. The gateway retries, so this
    client does not; a reply without choices (an error the gateway reports after it has answered 200) is a transport
    failure too."""

    def __init__(self, base_url: str, key: str, model: str):
        from openai import OpenAI
        self.openai = OpenAI(base_url=base_url, api_key=key, max_retries=0)
        self.model, self.calls = model, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        import openai
        self.calls += 1
        try:
            reply = self.openai.chat.completions.create(**kw)
        except openai.APIError as exc:
            raise TransportError(f"{type(exc).__name__}: {exc}"[:500]) from exc
        if not getattr(reply, "choices", None):
            raise TransportError(f"no reply: {getattr(reply, 'error', None)}"[:500])
        return reply


def _strip(messages: list[dict]) -> list[dict]:
    return [{**m, "content": [({"type": "image_url", "image_url": {"url": "[image]"}} if p.get("type") == "image_url"
                               else p) for p in m["content"]] if isinstance(m.get("content"), list) else m.get("content")}
            for m in messages]


def loop(pv, q: dict, stage: Path, client: Client, executor, cap: int, twin: str | None, stats: Counter):
    """``evaluate_single_data`` (one image, code enabled) with the cap: the official calls, in the official order."""
    import pv_twin
    args = {"client_type": "openai", "api_name": client.model, "exe_code": True, "max_tokens": 10000,
            "temperature": 0.6, "prompt": "vistool_with_img_info_v2",
            "prompt_template": str(Path(pv.__file__).resolve().parents[1] / "prompt_template" / "prompt_template_vis.json")}
    messages = pv.process_prompt_init(q["text"], [str(stage / q["image"])], args["prompt_template"], args["prompt"],
                                      args["api_name"])

    def call(stop):
        return pv.call_chatgpt_api(args, messages, client, max_tokens=args["max_tokens"], stop=stop,
                                   temperature=args["temperature"])

    text, stop_reason = call(["</code>"])
    clue = 1
    while stop_reason == "</code>" and client.calls < cap:
        messages = pv.update_messages_with_code(messages, text)
        code = text.split("```python")[-1].split("```")[0].strip()
        output, report = pv.execute_codes([code], messages, executor)[0][0]
        stats["code_runs"] += 1
        if report == "Done":
            error = None
            text_result = output.get("text") if isinstance(output, dict) else None
            images = output.get("images") if isinstance(output, dict) else None
        else:
            error, text_result, images = report, None, None
            stats["code_errors"] += 1
        if images:
            stats["figures"] += len(images)
            if twin == "black":
                images = [pv_twin.black_like(b) for b in images]
        messages, clue = pv.update_messages_with_execute_content(1, messages, images, text_result, error, clue)
        last = client.calls == cap - 1
        if last:                                            # the cap: this reply is the answer
            messages.append({"role": "user", "content": [{"type": "text", "text": ANSWER_NUDGE}]})
            stats["nudged"] += 1
        text, stop_reason = call(None if last else ["</code>"])
        if last:
            break
    messages = pv.update_messages_with_text(messages, text)
    return text, messages


def run_one(q: dict, stage: str, base_url: str, key: str, pv_root: str, cap: int, model: str, twin: str | None) -> dict:
    """One question in a fresh process (PyVision's executor forks a worker from it)."""
    stage_dir = Path(stage)
    scratch = stage_dir / "scratch" / str(q["seed"])
    scratch.mkdir(parents=True, exist_ok=True)
    os.chdir(scratch)                                       # what the model's code writes lands here
    os.environ.update(MPLCONFIGDIR=str(scratch), PV_TWIN=twin or "")
    if twin == "swap":
        os.environ["PV_TWIN_SWAP"] = str(stage_dir / q["swap_image"])
    sys.path[:0] = [pv_root, str(HERE)]
    from inference_engine import vis_inference_demo_gpt as pv
    from inference_engine.safe_persis_shared_vis_python_exe import PythonExecutor
    import pv_twin
    client = Client(base_url, key, model)
    executor = PythonExecutor(runtime_class=pv_twin.TwinRuntime if twin else None)
    stats: Counter = Counter()
    final, messages, error, harness_error = None, [], None, None
    t0 = time.time()
    try:
        final, messages = loop(pv, q, stage_dir, client, executor, cap, twin, stats)
    except TransportError as exc:
        error = str(exc)
    except Exception as exc:                                # PyVision's own failure: no answer, scored as wrong
        harness_error = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        del executor                                        # terminates the worker
    (stage_dir / "transcripts").mkdir(exist_ok=True)
    (stage_dir / "transcripts" / f"{q['seed']}.json").write_text(json.dumps(_strip(messages), indent=1))
    return {"seed": q["seed"], "final_text": final, "model_calls": client.calls, "error": error,
            "extra": {"harness_error": harness_error, "wall_s": round(time.time() - t0, 1), **stats}}


def run(stage: Path, base_url: str, key: str, pv_root: Path, cap: int, parallel: int, model: str) -> int:
    qs = [json.loads(line) for line in (stage / "questions.jsonl").read_text().splitlines()]
    twin = json.loads((stage / "stage.json").read_text()).get("twin")
    out = stage / "out.jsonl"
    done = {json.loads(line)["seed"] for line in out.read_text().splitlines() if line.strip()} if out.exists() else set()
    todo = [q for q in qs if q["seed"] not in done]
    print(f"pyvision: {len(todo)} of {len(qs)} questions to run (twin={twin}) via {base_url}", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(parallel, mp_context=ctx, max_tasks_per_child=1) as pool, out.open("a") as f:
        futs = {pool.submit(run_one, q, str(stage), base_url, key, str(pv_root), cap, model, twin): q for q in todo}
        for fut in as_completed(futs):
            q = futs[fut]
            try:
                row = fut.result()
            except Exception as exc:                        # the question's process died
                row = {"seed": q["seed"], "final_text": None, "model_calls": 0, "error": None,
                       "extra": {"harness_error": f"{type(exc).__name__}: {exc}"[:500]}}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"  q{q['task_id']} p{q['pass']}: calls={row['model_calls']} error={row['error']} "
                  f"{row['extra']}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--split", required=True)
    e.add_argument("--passes", type=int, required=True)
    e.add_argument("--stage", type=Path, required=True)
    e.add_argument("--twin", choices=("black", "swap"))
    r = sub.add_parser("run")
    r.add_argument("--stage", type=Path, required=True)
    r.add_argument("--gateway", type=Path, required=True, help="the gateway's directory: addr, token")
    r.add_argument("--model", default="bv-executor", help="the gateway's name for the executor")
    r.add_argument("--pyvision", type=Path, default=PV_DEFAULT, help="the pinned PyVision checkout")
    r.add_argument("--cap", type=int, default=12)
    r.add_argument("--parallel", type=int, default=16)
    c = sub.add_parser("collect")
    c.add_argument("--stage", type=Path, required=True)
    c.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        sys.path.insert(0, str(HERE.parent))
        import offline
        offline.go_offline(a.gateway)                       # the model's code reaches no host but the gateway
        base_url, key = offline.gateway(a.gateway, f"pyvision-{a.stage.resolve().name}")
        return run(a.stage.resolve(), base_url, key, a.pyvision.resolve(), a.cap, a.parallel, a.model)
    sys.path.insert(0, str(HERE.parents[1]))                # scripts/paper: bv_common
    import bv_common
    if a.cmd == "export":
        rows = bv_common.export(a.split, a.passes, a.stage, twin=a.twin)
        print(f"exported {len(rows)} questions to {a.stage}")
    else:
        print(bv_common.collect(a.stage, a.tag, system="PyVision", meta={"cap": 12}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
