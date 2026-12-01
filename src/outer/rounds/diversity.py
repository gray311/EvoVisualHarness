"""What a harness is made of, declared and exercised - the measure of component diversity.

Declared: read from the package (agent.yaml, tools, middleware code, sub-agents). Exercised: read from
its rollouts (which components the executor and the runtime actually used). A component that is
declared but never exercised is shown as such: diversity on paper is not diversity in behaviour.
"""
from __future__ import annotations

import ast
import math
import statistics as st
from collections import Counter
from pathlib import Path

import yaml

TYPES = ["prompt change", "skill", "auto-run tool", "executor-invoked tool", "built-in middleware",
         "middleware: on_start", "middleware: after_tool", "middleware: before_answer", "middleware: before_model",
         "middleware: on_frame", "visual memory", "sub-agent", "budget change"]
# The structural part of a harness: what it is built from, apart from parameter settings (a changed call
# budget, the built-in turn reminder). Two harnesses with the same mechanisms differ only in content.
MECHANISMS = ["prompt protocol", "skill", "auto-run tool", "executor-invoked tool", "sub-agents (orchestrated)",
              "sub-agents (on request)", "middleware: on_start", "middleware: after_tool", "middleware: before_answer",
              "middleware: before_model", "middleware: on_frame", "visual memory"]


def declared(pkg: Path, seed_prompt: str | None = None) -> dict:
    pkg = Path(pkg)
    agent = yaml.safe_load((pkg / "agent.yaml").read_text())
    system = (pkg / agent.get("system_prompt", "./system.md")).read_text()
    mws = agent.get("middlewares") or []
    auto = {(m.get("params") or {}).get("tool") for m in mws if "AutoTool" in str(m.get("import", ""))}
    tools = [yaml.safe_load((pkg / t["yaml_path"]).read_text())["name"] for t in agent.get("tools") or []]
    hooks, mw_consults = [], False
    for m in mws:
        if "GeneratedMiddleware" in str(m.get("import", "")):
            code = (pkg / m["params"]["py_path"]).read_text()
            hooks += [n.name for n in ast.walk(ast.parse(code))
                      if isinstance(n, ast.FunctionDef) and n.name in ("on_start", "after_tool", "before_answer", "before_model", "on_frame")]
            mw_consults = mw_consults or "call_subagent" in code
    builtin = [str(m.get("import", "")).split(":")[-1] for m in mws if "GeneratedMiddleware" not in str(m.get("import", ""))]
    d = {"auto_tools": sum(1 for t in tools if t in auto), "invoked_tools": sum(1 for t in tools if t not in auto),
         "skills": len(agent.get("skills") or []), "builtin_middlewares": builtin, "hooks": sorted(set(hooks)),
         "subagents": len(agent.get("subagents") or []), "max_iterations": agent.get("max_iterations"),
         "prompt_chars": len(system)}
    types = set()
    if seed_prompt is not None and system.strip() != seed_prompt.strip():
        types.add("prompt change")
    if d["skills"]:
        types.add("skill")
    if d["auto_tools"]:
        types.add("auto-run tool")
    if d["invoked_tools"]:
        types.add("executor-invoked tool")
    if [b for b in builtin if b != "AutoToolMiddleware"]:
        types.add("built-in middleware")
    for h in d["hooks"]:
        types.add(f"middleware: {h}")
    if d["subagents"]:
        types.add("sub-agent")
    if d["max_iterations"] not in (None, 12):
        types.add("budget change")
    code_all = " ".join((pkg / m["params"]["py_path"]).read_text() for m in mws if "GeneratedMiddleware" in str(m.get("import", "")))
    code_all += " ".join(p.read_text() for p in (pkg / "custom_tools").glob("*.py")) if (pkg / "custom_tools").exists() else ""
    if "memory_save" in code_all:
        types.add("visual memory")
    d["types"] = sorted(types, key=TYPES.index)
    mech = {t for t in types if t in MECHANISMS}
    if "prompt change" in types:
        mech.add("prompt protocol")
    if d["subagents"]:
        mech.add("sub-agents (orchestrated)" if mw_consults else "sub-agents (on request)")
    d["mechanisms"] = sorted(mech, key=MECHANISMS.index)
    return d


TYPE_TO_ARCH = {"skill": "skill", "auto-run tool": "auto-run tool", "executor-invoked tool": "executor-invoked tool",
                "middleware: on_start": "on_start", "middleware: after_tool": "after_tool",
                "middleware: before_answer": "before_answer", "middleware: before_model": "before_model",
                "middleware: on_frame": "on_frame",
                "visual memory": "visual memory", "sub-agent": "sub-agents"}
PART_TO_ARCH = {"skill": "skill", "auto-tool": "auto-run tool", "invoked-tool": "executor-invoked tool",
                "sub-agent": "sub-agents", "on_start": "on_start", "after_tool": "after_tool", "before_answer": "before_answer",
                "before_model": "before_model", "on_frame": "on_frame", "memory": "visual memory"}


def arch_set(types) -> frozenset:
    """A harness's shape as a set: its structural parts, without the prompt and parameter settings."""
    return frozenset(TYPE_TO_ARCH[t] for t in types or [] if t in TYPE_TO_ARCH)


def parts_set(parts) -> frozenset:
    out = set()
    for p in parts or []:
        k = str(p).strip().lower().replace("_tool", "-tool") if str(p).lower() in ("auto_tool", "invoked_tool") else str(p).strip().lower()
        k = {"middleware: on_start": "on_start", "middleware: after_tool": "after_tool",
             "middleware: before_answer": "before_answer", "subagent": "sub-agent", "sub-agents": "sub-agent"}.get(k, k)
        if k in PART_TO_ARCH:
            out.add(PART_TO_ARCH[k])
    return frozenset(out)


def jaccard_distance(a, b) -> float:
    a, b = set(a), set(b)
    return 0.0 if not (a | b) else 1 - len(a & b) / len(a | b)


def architecture(d: dict) -> str:
    """The mechanisms without the prompt: the harness's shape."""
    m = [x for x in d.get("mechanisms", []) if x != "prompt protocol"]
    return " + ".join(m) if m else "prompt only"


def mean_distance(decls: list[dict]) -> float:
    """Mean pairwise Jaccard distance between candidates' mechanism sets: 0 = all built the same way,
    1 = no two candidates share a mechanism."""
    sets = [set(d.get("mechanisms", [])) for d in decls]
    pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1:]]
    if not pairs:
        return 0.0
    return round(sum(1 - len(a & b) / len(a | b) if a | b else 0.0 for a, b in pairs) / len(pairs), 2)


def exercised(rollouts: list[dict]) -> dict:
    ok = [r for r in rollouts if not r.get("crashed")]
    if not ok:
        return {"crashed": len(rollouts)} if rollouts else {}
    def mean(f):
        return round(st.mean(f(r) for r in ok), 2)
    return {
        "invoked_tool_calls": mean(lambda r: sum(1 for c in r.get("calls", []) if not c.get("auto")
                                                 and c["tool"] not in ("LoadSkill", "ask_subagent"))),
        "auto_tool_runs": mean(lambda r: sum(1 for c in r.get("calls", []) if c.get("auto"))),
        "skill_loads": mean(lambda r: sum(1 for c in r.get("calls", []) if c["tool"] == "LoadSkill")),
        "subagent_calls": mean(lambda r: len(r.get("subagent_calls") or [])),
        "middleware_interventions": mean(lambda r: sum(1 for e in r.get("middleware_events") or [] if e.get("said"))),
        "challenges": mean(lambda r: r.get("challenges", 0)),
        **{f"{h}_fired": mean(lambda r, h=h: sum(1 for e in r.get("middleware_events") or [] if e.get("hook") == h
                                                 and (e.get("said") or e.get("images") or e.get("subagent_calls"))))
           for h in ("on_start", "after_tool", "before_answer", "before_model", "on_frame")},
        "memory_saves": mean(lambda r: (r.get("memory_ops") or {}).get("saves", 0)),
        "memory_loads": mean(lambda r: (r.get("memory_ops") or {}).get("loads", 0)),
        "subagent_failures": mean(lambda r: sum(1 for c in r.get("subagent_calls") or []
                                                if str(c.get("reply", "")).startswith("sub-agent call failed"))),
        "model_calls": mean(lambda r: r.get("model_calls", r.get("turns", 0))),
        "minutes": mean(lambda r: r.get("wall_s", 0) / 60),
        "crashed": sum(1 for r in rollouts if r.get("crashed")),
    }


def signature(d: dict) -> str:
    parts = []
    if d.get("auto_tools"):
        parts.append(f"auto-tool×{d['auto_tools']}")
    if d.get("invoked_tools"):
        parts.append(f"invoked-tool×{d['invoked_tools']}")
    if d.get("skills"):
        parts.append(f"skill×{d['skills']}")
    if d.get("subagents"):
        parts.append(f"sub-agent×{d['subagents']}")
    if d.get("hooks"):
        parts.append("mw[" + ",".join(d["hooks"]) + "]")
    b = [x.replace("Middleware", "") for x in d.get("builtin_middlewares") or [] if x != "AutoToolMiddleware"]
    if b:
        parts.append("builtin[" + ",".join(b) + "]")
    parts.append(f"budget {d.get('max_iterations')}")
    return " · ".join(parts) if parts else "prompt only"


def diversity(decls: list[dict]) -> dict:
    """Distinct component types and signatures across a set of candidates, and the entropy of type use."""
    types = Counter(t for d in decls for t in d.get("types", []))
    total = sum(types.values())
    ent = -sum(c / total * math.log2(c / total) for c in types.values()) if total else 0.0
    mech = Counter(m for d in decls for m in d.get("mechanisms", []))
    return {"candidates": len(decls), "types_present": sorted(types, key=TYPES.index),
            "n_types": len(types), "n_signatures": len({signature(d) for d in decls}),
            "type_entropy_bits": round(ent, 2), "type_counts": dict(types),
            "mechanisms_present": sorted(mech, key=MECHANISMS.index), "n_mechanisms": len(mech),
            "architectures": sorted({architecture(d) for d in decls}),
            "n_architectures": len({architecture(d) for d in decls}),
            "mean_distance": mean_distance(decls)}
