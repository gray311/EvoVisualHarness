"""Compile a harness spec into the package the runner loads.

``materialize`` writes agent.yaml, system.md, tools/*.tool.yaml, custom_tools/*.py, middlewares/*.py, subagents/*.md and
skills/*/SKILL.md, plus spec.json (the spec itself, for provenance and for the proposer to build on).
``package_hash`` identifies a package by the files that define its behaviour.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import yaml

from outer.genome.harness_spec import FAMILIES, INNER, MIDDLEWARES, VISTA_TOOLS, HarnessSpec


def materialize(spec: HarnessSpec, dest: Path, family: str = "discovery") -> Path:
    """Write the HarnessTTT-format package. Overwrites `dest`."""
    fam = FAMILIES[family]
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "tools").mkdir(parents=True)
    tools = [(n, b, None) for n, b in fam["task_tools"].items()]
    tools += [(n, VISTA_TOOLS[n], None) for n in spec.vista_tools]
    # task and VISTA tool schemas are copied verbatim from the fixed packages
    for n, _, _ in tools:
        src = INNER / ("baselines/vista_discovery" if n in VISTA_TOOLS else "harness_discovery") / "tools" / f"{n}.tool.yaml"
        shutil.copy(src, dest / "tools" / f"{n}.tool.yaml")
    if spec.custom_tools:
        (dest / "custom_tools").mkdir()
    for t in spec.custom_tools:
        (dest / "tools" / f"{t.name}.tool.yaml").write_text(yaml.safe_dump(
            {"type": "tool", "name": t.name, "description": t.description, "input_schema": t.input_schema},
            sort_keys=False))
        (dest / "custom_tools" / f"{t.name}.py").write_text(t.code)
        tools.append((t.name, "inner.runtime.custom_tool:custom_tool", f"./custom_tools/{t.name}.py"))
    if spec.generated_middlewares:
        (dest / "middlewares").mkdir()
    for m in spec.generated_middlewares:
        (dest / "middlewares" / f"{m.name}.py").write_text(m.code)
    if spec.subagents:
        (dest / "subagents").mkdir()
    for a in spec.subagents:
        (dest / "subagents" / f"{a.name}.md").write_text(a.system_prompt.strip() + "\n")
    skills = []
    for s in spec.skills:
        (dest / "skills" / s.name).mkdir(parents=True)
        (dest / "skills" / s.name / "SKILL.md").write_text(
            f"---\nname: {s.name}\ndescription: {json.dumps(s.description)}\n---\n\n{s.content.strip()}\n")
        skills.append(f"./skills/{s.name}")
    (dest / "system.md").write_text(spec.system_prompt.strip() + "\n")
    agent = {
        "type": "agent", "name": spec.name,
        "description": spec.rationale[:400],
        "system_prompt": "./system.md", "system_prompt_type": "file", "tool_call_mode": "structured",
        "max_iterations": min(int(spec.params.get("max_iterations", fam["max_turns"])), fam["max_turns"]),
        "keep_images": int(spec.params.get("keep_images", fam["keep_default"])),
        "tools": [{"name": n, "yaml_path": f"./tools/{n}.tool.yaml", "binding": b,
                   **({"extra_kwargs": {"py_path": p}} if p else {})} for n, b, p in tools],
        "stop_tools": list(fam["stop_tools"]),
        "skills": skills,
        "middlewares": [{"import": MIDDLEWARES[m["name"]], "params": m.get("params") or {}}
                        for m in spec.middlewares]
                       + [{"import": "inner.runtime.gen_middleware:GeneratedMiddleware",
                           "params": {"py_path": f"./middlewares/{m.name}.py", "name": m.name},
                           "description": m.description[:300]} for m in spec.generated_middlewares],
    }
    if spec.subagents:
        agent["subagents"] = [{"name": a.name, "description": a.description[:300],
                               "system_prompt": f"./subagents/{a.name}.md", "see_image": a.see_image}
                              for a in spec.subagents]
    (dest / "agent.yaml").write_text(yaml.safe_dump(agent, sort_keys=False, width=100))
    (dest / "spec.json").write_text(json.dumps(spec.to_json(), indent=1))
    return dest


def package_hash(root: Path) -> str:
    """Content hash over the files that define behaviour - two packages that hash equal are one harness."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "spec.json":
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]
