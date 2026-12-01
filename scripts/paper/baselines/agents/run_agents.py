#!/usr/bin/env python3
"""Claude Code and OpenCode on BabyVision: the coding agents as their makers ship them (pinned native binaries, their own
system prompts, tools and loops), with GPT-5.6 at xhigh as the model, one fresh session per question.

    A=scripts/paper/baselines/agents/run_agents.py
    python $A export --split paper_heldout --passes 3 --stage S                 # main environment: questions, images
    python3 $A run --agent claude-code --stage S --gateway G --bin B --python P # the job's container (no answers, keys)
    python $A collect --agent claude-code --stage S --tag claude_code_heldout   # main environment: the verdicts

What every question gets: an empty working directory holding its image (``image.png``/``.jpg``) and a fresh home; the
first message is the official question text, a line saying where the image file is, and the image itself; the agent's
own tools, minus the web (and OpenCode's code mode, subagents and image generation); a ``python3`` with the image
libraries PyVision's environment has (numpy, Pillow, OpenCV, scikit-image, SciPy, matplotlib); no internet besides the
gateway (proxy variables point at a dead port - not airtight, so the transcripts are audited in ``collect``).

The executor's calls go through the gateway under the alias ``bv-executor`` and a tag per question run
(``cc-<stage>-<seed>-<attempt>``), and the gateway holds each question to our runtime's cap (``--cap cc-=12 --cap
oc-=12``): the 12th call has tools disabled and asks for the answer, a 13th is refused. The agents' own caps are set to
the same 12 (Claude Code ``--max-turns``, OpenCode ``steps``). Auxiliary calls Claude Code makes on its small-model
setting go to ``bv-aux`` and are logged, not capped. The final answer is the agent's final message.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("EVH_ROOT") or HERE.parents[3])
CAP = 12
# a command or call that reaches the internet; matched in a transcript whose base64 runs are blanked first
NETWORK = re.compile(r"(?<![\w/+.-])(?:curl|wget|pip3? install|huggingface-cli|hf_hub_download|requests\.(?:get|post)|"
                     r"urllib\.request|load_dataset|git clone|https?://(?!127\.0\.0\.1|localhost)[\w-]+\.[\w.-]*[a-z])"
                     r"(?![\w+/=])")
BASE64 = re.compile(r"[A-Za-z0-9+/=]{40,}")


def _strip(obj):
    """A transcript without its base64 payloads."""
    if isinstance(obj, dict):
        return {k: ("[base64]" if k == "data" and isinstance(v, str) and len(v) > 512 else
                    "[image url]" if k == "url" and isinstance(v, str) and v.startswith("data:") else _strip(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _env(home: Path, gateway: Path, python: Path) -> dict:
    """The agent's whole environment: its home, the image-library python first on PATH, no route but to the gateway."""
    import offline
    return {"HOME": str(home), "PATH": f"{python.parent}:/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8",
            "TMPDIR": str(home / "tmp"), "MPLCONFIGDIR": str(home / ".mpl"), **offline.no_internet(gateway)}


def claude_code(q: dict, work: Path, image: Path, prompt: str, base: str, token: str, env: dict, binary: Path) -> dict:
    env |= {"CLAUDE_CONFIG_DIR": str(work / "home" / ".claude"), "ANTHROPIC_BASE_URL": base.removesuffix("/v1"),
            "ANTHROPIC_AUTH_TOKEN": token, "ANTHROPIC_MODEL": "bv-executor",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "bv-executor", "ANTHROPIC_DEFAULT_SONNET_MODEL": "bv-executor",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": "bv-aux", "CLAUDE_CODE_SUBAGENT_MODEL": "bv-aux",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_UPDATES": "1",
            "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1", "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "64000", "API_TIMEOUT_MS": "1800000", "BASH_DEFAULT_TIMEOUT_MS": "300000"}
    media = "image/jpeg" if image.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    first = {"type": "user", "message": {"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image", "source": {"type": "base64", "media_type": media,
                                     "data": base64.b64encode(image.read_bytes()).decode()}}]}}
    cmd = [str(binary), "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
           "--max-turns", str(CAP), "--tools", "Bash,Read,Edit,Write", "--permission-mode", "dontAsk",
           "--allowedTools", "Bash,Read,Edit,Write", "--strict-mcp-config"]
    p = subprocess.run(cmd, input=json.dumps(first) + "\n", capture_output=True, text=True, cwd=work, env=env,
                       timeout=4 * 3600)
    events = [json.loads(line) for line in p.stdout.splitlines() if line.strip().startswith("{")]
    result = next((e for e in reversed(events) if e.get("type") == "result"), {})
    texts = [c.get("text", "") for e in events if e.get("type") == "assistant"
             for c in (e.get("message") or {}).get("content") or [] if c.get("type") == "text"]
    final = result.get("result") if result.get("subtype") == "success" else (texts[-1] if texts else None)
    return {"final_text": final, "transcript": events, "stderr": p.stderr[-4000:],
            "extra": {"result": result.get("subtype"), "num_turns": result.get("num_turns"), "rc": p.returncode,
                      "usage": result.get("usage")}}


def opencode(q: dict, work: Path, image: Path, prompt: str, base: str, token: str, env: dict, binary: Path) -> dict:
    home = work / "home"
    env |= {"XDG_CONFIG_HOME": str(home / ".config"), "XDG_DATA_HOME": str(home / ".local/share"),
            "XDG_STATE_HOME": str(home / ".local/state"), "XDG_CACHE_HOME": str(home / ".cache"),
            "OPENCODE_CONFIG": str(HERE / "opencode.json"), "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
            "OPENCODE_DISABLE_CLAUDE_CODE": "1", "OPENCODE_DISABLE_MODELS_FETCH": "1",
            "OPENCODE_DISABLE_AUTOUPDATE": "1", "OPENCODE_DISABLE_FREE_MODELS": "1",
            "EVH_GW_URL": base, "EVH_GW_TOKEN": token}
    cmd = [str(binary), "run", "--standalone", "--format", "json", "--model", "evh/bv-executor",
           "--title", f"q{q['seed']}", "-f", image.name, prompt]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=work, env=env, timeout=4 * 3600)
    events = [json.loads(line) for line in p.stdout.splitlines() if line.strip().startswith("{")]
    steps: list[list[str]] = [[]]
    for e in events:
        if e.get("type") == "step_start":
            steps.append([])
        elif e.get("type") == "text":
            steps[-1].append((e.get("part") or {}).get("text") or e.get("text") or "")
    final = next(("".join(s) for s in reversed(steps) if "".join(s).strip()), None)
    session = None
    sid = next((e.get("sessionID") for e in events if e.get("sessionID")), None)
    if sid:
        x = subprocess.run([str(binary), "session", "export", sid, "--standalone"], capture_output=True, text=True,
                           cwd=work, env=env, timeout=600)
        session = json.loads(x.stdout) if x.stdout.strip().startswith("{") else None
    return {"final_text": final, "transcript": {"events": events, "session": session}, "stderr": p.stderr[-4000:],
            "extra": {"steps": sum(1 for e in events if e.get("type") == "step_start"), "rc": p.returncode,
                      "errors": [e for e in events if e.get("type") == "error"][:3]}}


AGENTS = {"claude-code": ("cc", "claude", claude_code), "opencode": ("oc", "opencode", opencode)}


def run_one(agent: str, q: dict, stage: Path, gateway: Path, binaries: Path, python: Path, attempt: int) -> dict:
    prefix, exe, fn = AGENTS[agent]
    work = Path("/tmp/bv") / agent / stage.name / f"{q['seed']}-{attempt}"
    shutil.rmtree(work, ignore_errors=True)
    (work / "home" / "tmp").mkdir(parents=True)
    image = work / f"image{Path(q['image']).suffix.lower()}"
    shutil.copyfile(stage / q["image"], image)
    import offline
    base, token = offline.gateway(gateway, f"{prefix}-{stage.name}-{q['seed']}-{attempt}")
    prompt = f"{q['text']}\n\nThe image is also in the working directory, as {image.name}."
    env = _env(work / "home", gateway, python)
    t0 = time.time()
    try:
        out = fn(q, work, image, prompt, base, token, env, binaries / exe)
        error = None
    except subprocess.TimeoutExpired:
        out, error = {"final_text": None, "transcript": None, "stderr": "", "extra": {}}, None
        out["extra"]["harness_error"] = "the agent ran past 4 hours"
    (stage / "transcripts").mkdir(exist_ok=True)
    (stage / "transcripts" / f"{agent}_{q['seed']}.json").write_text(
        json.dumps({"transcript": _strip(out["transcript"]), "stderr": out["stderr"]}, ensure_ascii=False))
    gone = re.search(r"(ECONNREFUSED|ConnectionRefused|fetch failed|socket hang up|5\d\d|unable to connect)",
                     out["stderr"] or "", re.I) and not out["final_text"]
    return {"seed": q["seed"], "final_text": out["final_text"], "model_calls": None,
            "error": error or ("transport: " + out["stderr"][-300:] if gone else None),
            "extra": {**out["extra"], "attempt": attempt, "wall_s": round(time.time() - t0, 1)}}


def run(agent: str, stage: Path, gateway: Path, binaries: Path, python: Path, parallel: int) -> int:
    qs = [json.loads(line) for line in (stage / "questions.jsonl").read_text().splitlines()]
    out = stage / "out.jsonl"
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()] if out.exists() else []
    done = {r["seed"] for r in rows if not r.get("error")}
    attempt = 1 + max((r["extra"].get("attempt", 0) for r in rows), default=0)
    todo = [q for q in qs if q["seed"] not in done]
    print(f"{agent}: {len(todo)} of {len(qs)} questions to run (attempt {attempt})", flush=True)
    with ThreadPoolExecutor(parallel) as pool, out.open("a") as f:
        for row in pool.map(lambda q: run_one(agent, q, stage, gateway, binaries, python, attempt), todo):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"  {row['seed']}: error={row['error']} {row['extra']}", flush=True)
    return 0


def collect(agent: str, stage: Path, tag: str) -> None:
    """The verdicts (main environment), the model calls each question made (the gateway's log), and the audit of the
    transcripts for attempts to reach the internet."""
    sys.path.insert(0, str(HERE.parents[1]))
    import bv_common
    prefix = AGENTS[agent][0]
    log = Path(os.environ.get("EVH_GATEWAY_LOG", ""))
    calls: dict[tuple[int, int], int] = {}                  # (seed, attempt) -> executor calls
    if log.is_file():
        for line in log.read_text().splitlines():
            row = json.loads(line)
            if str(row.get("tag", "")).startswith(f"{prefix}-{stage.name}-") and row.get("name") == "bv-executor":
                _, seed, attempt = row["tag"].rsplit("-", 2)
                calls[int(seed), int(attempt)] = calls.get((int(seed), int(attempt)), 0) + 1
    rows = [json.loads(line) for line in (stage / "out.jsonl").read_text().splitlines() if line.strip()]
    flagged = []
    for r in rows:
        r["model_calls"] = calls.get((r["seed"], r["extra"].get("attempt")), r.get("model_calls"))
        t = stage / "transcripts" / f"{agent}_{r['seed']}.json"
        hits = sorted(set(m.group(0) for m in NETWORK.finditer(BASE64.sub(" ", t.read_text())))) if t.exists() else []
        r["extra"]["network_audit"] = hits
        if hits:
            flagged.append((r["seed"], hits))
    (stage / "out.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"transcripts naming network access: {len(flagged)} {flagged[:10]}")
    name = {"claude-code": "Claude Code", "opencode": "OpenCode"}[agent]
    print(bv_common.collect(stage, tag, system=name, meta={"agent": agent, "cap": CAP}))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--split", required=True)
    e.add_argument("--passes", type=int, required=True)
    e.add_argument("--stage", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--agent", choices=sorted(AGENTS), required=True)
    r.add_argument("--stage", type=Path, required=True)
    r.add_argument("--gateway", type=Path, required=True, help="the gateway's directory: addr, token")
    r.add_argument("--bin", type=Path, required=True, help="the folder holding the pinned claude / opencode binaries")
    r.add_argument("--python", type=Path, required=True, help="the python3 the agents' shells get")
    r.add_argument("--parallel", type=int, default=12)
    c = sub.add_parser("collect")
    c.add_argument("--agent", choices=sorted(AGENTS), required=True)
    c.add_argument("--stage", type=Path, required=True)
    c.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        sys.path.insert(0, str(HERE.parent))                # offline.py
        return run(a.agent, a.stage.resolve(), a.gateway.resolve(), a.bin.resolve(), a.python, a.parallel)
    if a.cmd == "collect":
        collect(a.agent, a.stage.resolve(), a.tag)
        return 0
    sys.path.insert(0, str(HERE.parents[1]))
    import bv_common
    print(f"exported {len(bv_common.export(a.split, a.passes, a.stage))} questions to {a.stage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
