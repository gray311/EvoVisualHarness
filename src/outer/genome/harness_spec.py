"""The proposer's artifact: a harness spec, its schema checks, and how specs combine (patches, parents).

As in HarnessTTT (outer/genome/harness_spec.py -> outer/compiling/materialize.py), the proposer writes a spec and the
compiler (``outer.compiling.materialize``) turns it into the package the runner loads.

Nothing in the spec is a required component except the task's own interface - edit_solution,
evaluate_solution, finish - which every harness keeps because it is the task, not the harness.
Everything else is optional: VISTA's tools may be kept, dropped or replaced; custom tools are
free-form code; the empty roster is a legal spec.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path


INNER = Path(__file__).resolve().parents[2] / "inner"
TASK_TOOLS = {"edit_solution": "inner.tools.discovery:edit_solution",
              "evaluate_solution": "inner.tools.discovery:evaluate_solution",
              "finish": "inner.tools.discovery:finish"}
VISTA_TOOLS = {"view_solution": "inner.tools.visual:view_solution",
               "inspect": "inner.tools.visual:inspect",
               "read_pixels": "inner.tools.visual:read_pixels"}
MIDDLEWARES = {"budget_reminder": "inner.runtime.middleware:BudgetReminderMiddleware",
               "auto_view": "inner.runtime.middleware:AutoViewMiddleware",
               "turn_reminder": "inner.runtime.middleware:TurnReminderMiddleware",
               "auto_tool": "inner.runtime.middleware:AutoToolMiddleware"}
NAME = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
MAX_TURNS = 36   # the seed harness's max_iterations, as in HarnessTTT's inner agent.yaml
SKILL_NAME = re.compile(r"^[a-z][a-z0-9-]{1,40}$")

# What each task family fixes. Discovery: the task's interface is edit/evaluate/finish and VISTA's
# tools are on offer. QA (BabyVision): the task has no tools of its own - a reply without a tool
# call is the answer - and VISTA's tools are NOT on offer: the proposer is never shown them or told
# of them, so any image-reading tool it builds is its own proposal. Turn caps are the seed's.
FAMILIES = {
    "discovery": {"task_tools": TASK_TOOLS, "stop_tools": ["finish"], "max_turns": MAX_TURNS, "min_turns": 8,
                  "middlewares": ("budget_reminder", "auto_view"), "vista": True, "keep_default": 8},
    "qa": {"task_tools": {}, "stop_tools": [], "max_turns": 12, "min_turns": 1,
           "middlewares": ("turn_reminder", "auto_tool"), "vista": False, "keep_default": 24,
           "generated_middleware": True, "subagents": True},
}


def family_of(task_name: str) -> str:
    from inner.tasks.registry import is_qa
    return "qa" if is_qa(task_name) else "discovery"


@dataclass
class CustomTool:
    name: str
    description: str
    input_schema: dict
    code: str
    selftest_args: dict = field(default_factory=dict)


@dataclass
class Skill:
    name: str
    description: str
    content: str


@dataclass
class SubAgent:
    name: str
    description: str
    system_prompt: str
    see_image: bool = True


@dataclass
class GeneratedMW:
    name: str
    description: str
    code: str


@dataclass
class HarnessSpec:
    name: str
    rationale: str
    system_prompt: str
    skills: list[Skill] = field(default_factory=list)
    vista_tools: list[str] = field(default_factory=list)
    custom_tools: list[CustomTool] = field(default_factory=list)
    middlewares: list[dict] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    subagents: list[SubAgent] = field(default_factory=list)
    generated_middlewares: list[GeneratedMW] = field(default_factory=list)

    @staticmethod
    def from_json(d: dict, family: str = "discovery") -> "HarnessSpec":
        fam = FAMILIES[family]
        return HarnessSpec(
            name=re.sub(r"[^a-z0-9_]+", "_", str(d.get("name", "candidate")).lower())[:40] or "candidate",
            rationale=str(d.get("rationale", ""))[:3000],
            system_prompt=str(d.get("system_prompt", "")),
            skills=[Skill(str(s.get("name", "")), str(s.get("description", "")), str(s.get("content", "")))
                    for s in d.get("skills") or []],
            vista_tools=[t for t in d.get("vista_tools") or [] if t in VISTA_TOOLS] if fam["vista"] else [],
            custom_tools=[CustomTool(str(t.get("name", "")), str(t.get("description", "")),
                                     t.get("input_schema") or {"type": "object", "properties": {}},
                                     str(t.get("code", "")), t.get("selftest_args") or {})
                          for t in d.get("custom_tools") or []],
            middlewares=[m for m in d.get("middlewares") or [] if m.get("name") in fam["middlewares"] and not m.get("code")],
            subagents=[SubAgent(str(a.get("name", "")), str(a.get("description", "")), str(a.get("system_prompt", "")),
                                bool(a.get("see_image", True)))
                       for a in (d.get("subagents") or [])] if fam.get("subagents") else [],
            generated_middlewares=[GeneratedMW(str(m.get("name", "")), str(m.get("description", "")), str(m.get("code", "")))
                                   for m in (d.get("middlewares") or []) if m.get("code")]
                                  if fam.get("generated_middleware") else [],
            params={k: v for k, v in (d.get("params") or {}).items()
                    if k in ("max_iterations", "keep_images")})

    def problems(self, family: str = "discovery") -> list[str]:
        """Structural problems that make the spec un-materialisable. Empty list = fine."""
        fam = FAMILIES[family]
        out = []
        if len(self.system_prompt.strip()) < 40:
            out.append("system_prompt is missing or trivially short")
        names = set(fam["task_tools"]) | set(self.vista_tools)
        for t in self.custom_tools:
            if not NAME.match(t.name):
                out.append(f"custom tool name {t.name!r} must match {NAME.pattern}")
            if t.name in names:
                out.append(f"custom tool name {t.name!r} collides with another tool")
            names.add(t.name)
            if not isinstance(t.input_schema, dict) or t.input_schema.get("type") != "object":
                out.append(f"{t.name}: input_schema must be a JSON-schema object")
        for s in self.skills:
            if not SKILL_NAME.match(s.name):
                out.append(f"skill name {s.name!r} must match {SKILL_NAME.pattern}")
        mi = self.params.get("max_iterations", fam["max_turns"])
        if not isinstance(mi, int) or not fam["min_turns"] <= mi <= fam["max_turns"]:
            # Capped at the seed's turn budget. Turns, not evaluations, bind (every 20-evaluation
            # baseline rollout hit the 36-turn cap first), so a harness allowed more turns would buy
            # score with compute. It may spend its turns differently; it may not have more of them.
            out.append(f"params.max_iterations must be an int in [{fam['min_turns']}, {fam['max_turns']}] "
                       "(the seed's turn budget)")
        for m in self.middlewares:
            if m.get("name") == "auto_tool" and (m.get("params") or {}).get("tool") not in {t.name for t in self.custom_tools}:
                out.append("auto_tool must name one of this harness's custom tools")
        seen = set()
        for a in self.subagents:
            if not NAME.match(a.name) or a.name in seen:
                out.append(f"sub-agent name {a.name!r} must match {NAME.pattern} and be unique")
            seen.add(a.name)
            if len(a.system_prompt.strip()) < 20:
                out.append(f"sub-agent {a.name}: system_prompt is missing or trivially short")
        seen = set()
        for m in self.generated_middlewares:
            if not NAME.match(m.name) or m.name in seen or m.name in fam["middlewares"]:
                out.append(f"middleware name {m.name!r} must match {NAME.pattern}, be unique, and not reuse a built-in name")
            seen.add(m.name)
        ki = self.params.get("keep_images", 8)
        if not isinstance(ki, int) or not 0 <= ki <= 24:
            out.append("params.keep_images must be an int in [0, 24]")
        return out

    def to_json(self) -> dict:
        return asdict(self)


def item_key(key: str, x: dict) -> str:
    """Identity of a component within its list. Built-in auto_tool entries are told apart by the tool they run
    (one harness may run several tools automatically); everything else by name."""
    if key == "middlewares" and x.get("name") == "auto_tool" and not x.get("code"):
        return "auto_tool:" + str((x.get("params") or {}).get("tool"))
    return str(x.get("name"))


def merge_parents(parents: list[dict], labels: list[str]) -> dict:
    """Several harnesses combined into one starting point (proposer format): the union of their components (a
    name clash keeps the first parent's), their prompts one after another, the first parent's settings with
    the largest call budget. A proposal then edits this union as a patch, like any other parent - so parts
    that helped in different lineages can be put together and, e.g., routed by question type."""
    out = {k: v for k, v in parents[0].items()}
    out["system_prompt"] = "\n\n".join(f"# Prompt of {lab}\n{p.get('system_prompt', '')}" for lab, p in zip(labels, parents))
    for key in ("skills", "custom_tools", "subagents", "middlewares"):
        items, seen = [], set()
        for p in parents:
            for x in p.get(key) or []:
                k = item_key(key, x)
                if k not in seen:
                    seen.add(k)
                    items.append(dict(x))
        out[key] = items
    budgets = [int((p.get("params") or {}).get("max_iterations", 12)) for p in parents]
    out["params"] = {**(parents[0].get("params") or {}), "max_iterations": max(budgets)}
    out["name"] = "merged_parents"
    return out


def merge_patch(parent: dict, patch: dict) -> dict:
    """A proposal may be a PATCH on its parent harness ("inherit_from_parent": true): it lists only what it
    adds or replaces (by name) and what it removes ("remove": [names]); everything else is the parent's.
    Shorter proposals stay within the endpoint's ~6-minute call ceiling, and one proposal can change one
    dimension without rewriting the rest."""
    if not patch.get("inherit_from_parent"):
        return patch
    out = {k: v for k, v in parent.items()}
    for k in ("name", "rationale"):
        out[k] = patch.get(k, out.get(k))
    if patch.get("system_prompt"):
        out["system_prompt"] = patch["system_prompt"]
    out["params"] = {**(parent.get("params") or {}), **(patch.get("params") or {})}
    removed = set(patch.get("remove") or [])
    removed_tools = {x.get("name") for x in parent.get("custom_tools") or []} & removed
    for key in ("skills", "custom_tools", "middlewares", "subagents"):
        items = [dict(x) for x in (parent.get(key) or []) if x.get("name") not in removed
                 and item_key(key, x) not in removed
                 # a removed tool takes its auto_tool entry with it
                 and not (key == "middlewares" and (x.get("params") or {}).get("tool") in removed_tools and not x.get("code"))]
        for new in patch.get(key) or []:
            items = [x for x in items if item_key(key, x) != item_key(key, new)] + [new]
        out[key] = items
    out["inherited_from"] = patch.get("parent", "parent")
    return out


def to_proposer_format(spec: dict) -> dict:
    """A stored spec (spec.json) in the shape the proposer writes: generated middlewares go back into
    "middlewares" with their code, and the internal fields are dropped."""
    out = {k: v for k, v in spec.items() if k not in ("generated_middlewares", "vista_tools", "inherited_from")}
    out["middlewares"] = list(spec.get("middlewares") or []) + [
        {"name": m["name"], "description": m.get("description", ""), "code": m.get("code", "")}
        for m in spec.get("generated_middlewares") or []]
    return out
