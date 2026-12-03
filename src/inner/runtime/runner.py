"""Run one harness package against one task: the inner loop.

Reads a harness package in HarnessTTT's format -

    agent.yaml            system_prompt, tools (yaml_path + binding [+ extra_kwargs]),
                          stop_tools, skills, middlewares, max_iterations, limits
    system.md             the executor's system prompt
    tools/*.tool.yaml     tool schemas (type: tool, name, description, input_schema)
    skills/<n>/SKILL.md   playbooks, loaded on demand through LoadSkill
    custom_tools/<n>.py   generated tools, run(ctx, args), bound to the one dispatcher

- and drives the frozen executor through it. HarnessTTT runs these packages on NexAU; this is a
small runner for the same format against an API executor, so a package evolved here stays
loadable there (the dispatcher bindings would need renaming, nothing else).

Visual extension: a tool's images (ctx.show) reach the executor as a user message of image parts
directly after the tool results, and only the most recent `keep_images` stay in context - older
ones are replaced by a placeholder, so the images in context are a budget the harness controls.
"""
from __future__ import annotations

import base64
import importlib
import json
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from inner.runtime import custom_tool, middleware
from inner.runtime.context import Session, ToolContext, clip
from inner.runtime.llm import EXECUTOR, LLMError, Usage, chat
from inner.tasks.discovery import DiscoveryTask

VISUAL_TOOL_HINT = ("view", "inspect", "pixel", "render", "draw", "plot", "show", "overlay", "image")


@dataclass
class Harness:
    root: Path
    spec: dict
    system: str
    tools: list[dict]                       # OpenAI function schemas
    bindings: dict[str, Callable]           # name -> run(ctx, args)
    generated: set[str]                     # names of generated tools
    skills: dict[str, dict]                 # name -> {description, content}
    stop_tools: set[str]
    middlewares: list
    subagents: dict = field(default_factory=dict)   # name -> {description, system, see_image}

    @property
    def name(self) -> str:
        return str(self.spec.get("name", self.root.name))


def load_harness(root: str | Path) -> Harness:
    root = Path(root)
    spec = yaml.safe_load((root / "agent.yaml").read_text())
    system = (root / spec.get("system_prompt", "system.md")).read_text()
    tools, bindings, generated = [], {}, set()
    for t in spec.get("tools") or []:
        schema = yaml.safe_load((root / t["yaml_path"]).read_text())
        name = schema["name"]
        tools.append({"type": "function", "function": {
            "name": name, "description": str(schema.get("description", "")).strip(),
            "parameters": schema.get("input_schema") or {"type": "object", "properties": {}}}})
        binding = t["binding"]
        if binding.endswith(":custom_tool"):
            py = (t.get("extra_kwargs") or {}).get("py_path")
            bindings[name] = custom_tool.load_file(root / py)
            generated.add(name)
        else:
            mod, fn = binding.split(":")
            bindings[name] = getattr(importlib.import_module(mod), fn)
    skills = {}
    for s in spec.get("skills") or []:
        md = (root / s / "SKILL.md").read_text()
        meta, body = {}, md
        if md.startswith("---"):
            _, front, body = md.split("---", 2)
            meta = yaml.safe_load(front) or {}
        skills[meta.get("name", Path(s).name)] = {"description": meta.get("description", ""),
                                                  "content": body.strip()}
    if skills:
        tools.append({"type": "function", "function": {
            "name": "LoadSkill", "description": "Load an available skill's complete playbook by name.",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                           "required": ["name"]}}})
    subagents = {}
    for a in spec.get("subagents") or []:
        subagents[a["name"]] = {"description": str(a.get("description", "")),
                                "system": (root / a["system_prompt"]).read_text(),
                                "see_image": bool(a.get("see_image", True))}
    if subagents:
        # one built-in tool reaches every declared sub-agent; each call spends one model call of the budget
        tools.append({"type": "function", "function": {
            "name": "ask_subagent",
            "description": ("Consult one of this harness's sub-agents (another instance of the model with its own "
                            "instructions). Each call spends one model call of this rollout's budget. Sub-agents: "
                            + "; ".join(f"{k}: {v['description'][:200]}" for k, v in subagents.items())),
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "enum": sorted(subagents)},
                "request": {"type": "string", "description": "What you want from the sub-agent."},
                "attach_image": {"type": "boolean", "description": "Send it the question image (default true)."}},
                "required": ["name", "request"]}}})
    return Harness(root, spec, system, tools, bindings, generated, skills,
                   set(spec.get("stop_tools") or ["finish"]), middleware.build(spec.get("middlewares"), root),
                   subagents)


@dataclass
class Rollout:
    harness: str
    task: str
    seed: int
    blank_visual: bool
    best_score: float = 0.0
    seed_score: float = 0.0
    evals_used: int = 0
    turns: int = 0
    images_shown: int = 0
    finished: bool = False
    crashed: bool = False
    error: str | None = None
    wall_s: float = 0.0
    calls: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    best_program: str = ""
    usage: dict = field(default_factory=dict)

    def tool_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.calls:
            out[c["tool"]] = out.get(c["tool"], 0) + 1
        return out

    def visual_calls(self) -> int:
        return sum(1 for c in self.calls if c.get("n_images", 0) > 0)


def _contract(h: Harness, session: Session) -> str:
    tools = [t["function"]["name"] for t in h.tools]
    lines = ["Authoritative runtime component contract (generated from the mounted agent.yaml):",
             f"- tools: {', '.join(tools)}",
             f"- evaluator budget: {session.eval_budget} evaluations",
             f"- turn limit: {int(h.spec.get('max_iterations', 36))}"]
    if h.skills:
        lines.append("- skills (load with LoadSkill): " + "; ".join(
            f"{k} - {v['description'][:160]}" for k, v in h.skills.items()))
    return "\n".join(lines)


def _image_message(images: list[tuple[Any, str]], tool_names: list[str]) -> dict:
    parts: list[dict] = [{"type": "text", "text": f"[images returned by {', '.join(tool_names)}]"}]
    for img, caption in images:
        if caption:
            parts.append({"type": "text", "text": caption})
        parts.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(img.png()).decode()}})
    return {"role": "user", "content": parts, "_evh_images": len(images)}


def _evict(messages: list[dict], keep: int) -> None:
    """Keep only the most recent `keep` images in context; older ones become a placeholder. The NEWEST image
    message is always kept, whatever `keep` says: it holds what a tool produced for the coming turn, so even with
    keep_images 0 the model sees every image once."""
    seen = 0
    newest = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("_evh_images", 0)), None)
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        n = m.get("_evh_images", 0)
        if not n:
            continue
        if i == newest or m.get("_evh_pinned") or seen + n <= keep:
            seen += n
            continue
        m["content"] = [p for p in m["content"] if p.get("type") != "image_url"] + [
            {"type": "text", "text": f"[{n} earlier image(s) dropped from context to save budget]"}]
        m["_evh_images"] = 0
        m["_evh_was_images"] = n


def run(harness: Harness, task: DiscoveryTask, *, seed: int = 0, eval_budget: int = 20,
        blank_visual: bool = False, model: str = EXECUTOR, max_tokens: int = 8192,
        temperature: float = 0.7) -> Rollout:
    t0 = time.time()
    session = Session(task, eval_budget=eval_budget, blank_visual=blank_visual,
                      progress=f"{harness.name} s{seed}{' blank' if blank_visual else ''}")
    ctx = ToolContext(session)
    out = Rollout(harness.name, task.name, seed, blank_visual, best_score=session.score(),
                  seed_score=session.score())
    usage = Usage()
    keep = int(harness.spec.get("keep_images", 8))
    max_iter = int(harness.spec.get("max_iterations", 36))
    messages: list[dict] = [
        {"role": "system", "content": harness.system},
        {"role": "user", "content": (
            f"{task.description}\n\nCurrent program (score {session.score():.6g}):\n```python\n"
            f"{session.program}\n```\n\n{_contract(harness, session)}\n\n"
            f"(rollout seed {seed})")},
    ]
    try:
        for turn in range(max_iter):
            for mw in harness.middlewares:
                new = mw.before_model(session, messages)
                if new is not None:
                    messages = new
            _evict(messages, keep)
            wire = [{k: v for k, v in m.items() if not k.startswith("_evh")} for m in messages]
            msg = chat(model, wire, tools=harness.tools, max_tokens=max_tokens,
                       temperature=temperature, usage=usage,
                       label=f"{harness.name} s{seed} t{turn + 1}{' blank' if blank_visual else ''}")
            out.turns = turn + 1
            tool_calls = msg.get("tool_calls") or []
            assistant = {"role": "assistant", "content": msg.get("content") or ""}
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            messages.append(assistant)
            if not tool_calls:
                messages.append({"role": "user", "content":
                                 "[framework] Make exactly one tool call per turn. If you are done, call finish."})
                continue
            shown_all, shown_by = [], []
            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                session.shown = []
                if name == "LoadSkill":
                    sk = harness.skills.get(str(args.get("name", "")))
                    result = sk["content"] if sk else f"unknown skill; available: {list(harness.skills)}"
                elif name in harness.bindings:
                    fn_ = harness.bindings[name]
                    if name in harness.generated:
                        result = custom_tool.run_guarded(fn_, ctx, args)
                    else:
                        try:
                            result = fn_(ctx, args)
                        except Exception:
                            result = "tool error: " + traceback.format_exc(limit=2)[-600:]
                    for mw in harness.middlewares:
                        mw.after_tool(ctx, name, result)
                else:
                    result = f"unknown tool {name!r}"
                n_img = len(session.shown)
                out.calls.append({"turn": turn + 1, "tool": name, "generated": name in harness.generated,
                                  "n_images": n_img, "head": str(result)[:200]})
                messages.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{turn}"),
                                 "content": clip(result, 12000)})
                if n_img:
                    shown_all.extend(session.shown)
                    shown_by.append(name)
                    out.images_shown += n_img
                if name in harness.stop_tools:
                    session.finished = True
            if shown_all:
                messages.append(_image_message(shown_all[:12], shown_by))
            if session.finished:
                out.finished = True
                break
            if session.budget_left() <= 0 and turn >= max_iter - 1:
                break
    except LLMError as exc:
        out.crashed, out.error = True, f"LLMError: {exc}"[:400]
    except Exception:
        out.crashed, out.error = True, traceback.format_exc(limit=3)[-600:]
    out.best_score, out.evals_used = session.score(), session.evals_used
    out.best_program, out.history = session.best_program, session.history
    out.usage, out.wall_s = usage.summary(), round(time.time() - t0, 1)
    return out


def rollout_record(r: Rollout) -> dict:
    d = asdict(r)
    d["tool_counts"] = r.tool_counts()
    d["visual_calls"] = r.visual_calls()
    return d
