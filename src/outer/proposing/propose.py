"""The proposer: one call to the proposer model, which returns one harness spec.

Its input is a task dossier plus the taxonomy, the library and the rejects:

* the task description and the shape of its state,
* the task's views AS IMAGES - the seed's render and the incumbent's best render. The proposer is
  a VLM choosing a visual apparatus; it should look at what the task shows;
* the incumbent harness, verbatim, and its rollouts uncompressed enough to reason from: score
  trajectories, per-tool call counts, and the raw heads of tool results - which is where a
  refusal like VISTA's "pixel readout color limit has been reached" shows up (Meta-Harness: text
  optimisers that compress feedback lose exactly this);
* every rejected proposal with the evidence-check cell it failed in (SkillOpt's rejected-edit
  buffer - a reject without its reason teaches nothing);
* library entries from other tasks - the transfer;
* the visual operation taxonomy (config/visual_taxonomy.json) as prior knowledge, never as slots to fill.

Proposals within a round are diversified (fixed focus hints, or the proposer's own brainstorm of dimensions): proposing
the same way several times mostly proposes the same thing.
"""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

import yaml

from inner.runtime.llm import PROPOSER, LLMError, Usage, chat
from outer.genome.harness_spec import HarnessSpec

OUTER = Path(__file__).resolve().parents[1]                     # src/outer: the proposer's own prompts live in harness/
# the visual operation taxonomy: 42 operations in eight families, task-property priors, design principles, negative evidence
TAXONOMY = Path(os.environ.get("EVH_TAXONOMY")
                or Path(os.environ.get("EVH_ROOT") or Path(__file__).resolve().parents[3]) / "config" / "visual_taxonomy.json")
FOCI = [
    "Build a task-specific DIAGNOSTIC VIEW: a custom tool that draws, from the state, exactly what "
    "the score cannot show - and make the executor use it.",
    "Fix the WORKFLOW: when the executor looks, what it does with what it sees, and how it spends "
    "its evaluations. Prefer changing the system prompt and skills over adding tools.",
    "SUBTRACT: find a tool or instruction the evidence shows is unused, refused or harmful, and "
    "remove or replace it. A smaller harness that does better is a good result.",
    "Free choice: the change you believe the evidence most strongly supports.",
]


def spec_drift(root: Path) -> list[str]:
    """Where a package's spec.json no longer matches its files. The loop and the proposer read spec.json; the
    runtime runs the files. Editing one alone makes every child carry code that is not the harness that was measured."""
    p = Path(root) / "spec.json"
    if not p.exists():
        return []
    s, out = json.loads(p.read_text()), []

    def same(label: str, text: str, f: Path):
        if not f.exists():
            out.append(f"{label}: {f.relative_to(root)} is missing")
        elif (text or "").strip() != f.read_text().strip():
            out.append(f"{label}: spec.json differs from {f.relative_to(root)}")
    same("system prompt", s.get("system_prompt", ""), root / "system.md")
    for t in s.get("custom_tools") or []:
        same(f"tool {t['name']}", t.get("code", ""), root / "custom_tools" / f"{t['name']}.py")
    for m in s.get("generated_middlewares") or []:
        same(f"middleware {m['name']}", m.get("code", ""), root / "middlewares" / f"{m['name']}.py")
    for a in s.get("subagents") or []:
        same(f"sub-agent {a['name']}", a.get("system_prompt", ""), root / "subagents" / f"{a['name']}.md")
    for k in s.get("skills") or []:
        f = root / "skills" / k["name"] / "SKILL.md"
        if not f.exists() or (k.get("content") or "").strip() not in f.read_text():
            out.append(f"skill {k['name']}: spec.json differs from {f.relative_to(root)}")
    return out


def package_as_spec(root: Path) -> dict:
    """A harness package rendered as the spec format, so the proposer always reads one shape."""
    agent = yaml.safe_load((root / "agent.yaml").read_text())
    if (root / "spec.json").exists():
        drift = spec_drift(root)
        if drift:
            raise ValueError(f"{root}: spec.json does not match the package files ({'; '.join(drift)})")
        return json.loads((root / "spec.json").read_text())
    spec = {"name": agent.get("name"), "rationale": agent.get("description", ""),
            "system_prompt": (root / "system.md").read_text(), "skills": [], "vista_tools": [],
            "custom_tools": [], "middlewares": [], "params": {"max_iterations": agent.get("max_iterations", 36),
                                                            "keep_images": agent.get("keep_images", 8)}}
    for s in agent.get("skills") or []:
        md = (root / s / "SKILL.md").read_text()
        spec["skills"].append({"name": Path(s).name, "content": md})
    for t in agent.get("tools") or []:
        if t["binding"].startswith("inner.tools.visual:"):
            spec["vista_tools"].append(t["name"])
    for m in agent.get("middlewares") or []:
        spec["middlewares"].append({"import": m.get("import"), "params": m.get("params")})
    return spec


def taxonomy_text(exclude_vista: bool = False) -> str:
    """The taxonomy as text. With exclude_vista, every entry whose evidence comes from VISTA itself
    is dropped (our measurements of VISTA's read_pixels on ARC and on renders, and the readout
    operation it is the source of): on BabyVision, VISTA's home benchmark, the proposer must
    arrive at its own tools rather than be pointed at VISTA's."""
    t = json.loads(TAXONOMY.read_text())
    if exclude_vista:
        t = {k: ([e for e in v if "VISTA" not in str(e.get("source", ""))] if isinstance(v, list) else v)
             for k, v in t.items()}
        dropped = {e.get("name") for e in json.loads(TAXONOMY.read_text())["operations"]
                   if "VISTA" in str(e.get("source", ""))}
        t["property_to_operation"] = [dict(e, operations=[o for o in e["operations"] if o not in dropped])
                                      for e in t["property_to_operation"]]
    lines = ["PRINCIPLES:"] + [f"- {p['rule']} {p['why']}" for p in t["principles"]]
    lines.append("\nOPERATIONS the literature has used (name | what | in->out):")
    lines += [f"- {o['name']} | {o['what']} | {o['io']}" for o in t["operations"]]
    lines.append("\nTASK PROPERTY -> operations (direction of the evidence):")
    lines += [f"- {p['property']}: {', '.join(p['operations'])} - {p['direction']}"
              for p in t["property_to_operation"]]
    lines.append("\nNEGATIVE EVIDENCE (weigh as heavily as the positives):")
    lines += [f"- [{n['category']}] {n['claim']}" for n in t["negative_evidence"]]
    return "\n".join(lines)


def rollout_digest(rollouts: list[dict], limit_calls: int = 14) -> str:
    out = []
    for r in rollouts:
        if r.get("crashed"):
            out.append(f"- seed {r['seed']}: CRASHED (transport) - excluded")
            continue
        traj = " ".join(f"{h['score']:.4f}" if h["valid"] else "x" for h in r.get("history", [])[:20])
        out.append(f"- seed {r['seed']}: best {r['best_score']:.5f} (seed program {r['seed_score']:.5f}); "
                   f"evals {r['evals_used']}, turns {r['turns']}, images received {r['images_shown']}; "
                   f"tool calls {r.get('tool_counts') or {}}\n  score after each evaluation: {traj}")
        notable = [c for c in r.get("calls", []) if c["tool"] not in ("edit_solution",)]
        for c in notable[:limit_calls]:
            out.append(f"    turn {c['turn']} {c['tool']} -> {c['head'][:150]}")
    return "\n".join(out)


def build_messages(task, *, incumbent_pkg: Path, incumbent_rollouts: list[dict], seed_png: bytes,
                   best_png: bytes | None, state_example: dict, rejects: list[dict], library: dict,
                   history: list[dict], focus: str) -> list[dict]:
    def img(b: bytes) -> dict:
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}

    state_schema = {k: (f"list[{len(v)}]" + (f" e.g. {json.dumps(v[:2])}" if v else "")) if isinstance(v, list)
                    else repr(v) for k, v in state_example.items()}
    parts: list[dict] = [{"type": "text", "text": (
        f"# Task: {task.name}\n\n{task.description}\n\n"
        f"## State a custom tool can read (ctx.state())\n{json.dumps(state_schema, indent=1)}\n\n"
        f"## Seed program\n```python\n{task.seed_program}\n```\n\n"
        "## The task's default render of the SEED program's state:")}, img(seed_png)]
    if best_png:
        parts += [{"type": "text", "text": "## The default render of the INCUMBENT's best state found:"}, img(best_png)]
    parts.append({"type": "text", "text": (
        f"## Incumbent harness (verbatim)\n```json\n{json.dumps(package_as_spec(incumbent_pkg), indent=1)[:14000]}\n```\n\n"
        f"## Incumbent rollouts (same seeds your harness will be run on)\n{rollout_digest(incumbent_rollouts)}\n\n"
        f"## Earlier rounds\n{json.dumps(history, indent=1)[:5000] if history else '(none yet)'}\n\n"
        f"## Rejected proposals, with the reason each was rejected\n"
        f"{json.dumps(rejects, indent=1)[:7000] if rejects else '(none yet)'}\n\n"
        f"## Library: harnesses and operations accepted on OTHER tasks\n"
        f"{json.dumps(library, indent=1)[:7000] if library.get('harnesses') or library.get('operations') else '(empty)'}\n\n"
        f"## Taxonomy - prior knowledge from the thinking-with-images literature, not a checklist\n{taxonomy_text()}\n\n"
        f"## Your focus for this proposal\n{focus}\n\n"
        "Return one harness as a single JSON object in a ```json fenced block.")})
    return [{"role": "system", "content": (OUTER / "harness" / "system_discovery.md").read_text()},
            {"role": "user", "content": parts}]


# Focus hints for one-image question tasks. Same rotation as FOCI; the first asks for A visual tool
# and names none - which tool, what it computes and how it is shown are the proposer's to decide.
FOCI_QA = [
    # the visual-tool focus asks for a tool the EXECUTOR invokes with arguments it chooses (one-shot views computed
    # before the first turn are left to the other foci). No operation is named: which one, and how it is shown, is
    # the proposer's to decide.
    "Build an INTERACTIVE VISUAL TOOL: new code that the executor CALLS ITSELF while it reasons, with "
    "arguments it chooses for the image in front of it, so it can examine what it needs at the moment it "
    "needs it. A view computed once and handed over before the first turn does not count for this focus. "
    "Draw on the operation vocabulary in the taxonomy, write the system prompt and skills so the executor "
    "actually calls the tool, and leave it the turns to do so.",
    "Fix the WORKFLOW: how the executor reads the image, when it commits to an answer, and how it "
    "checks itself. Prefer changing the system prompt and skills over adding tools.",
    "SUBTRACT: find an instruction or tool the evidence shows is unused, misleading or harmful, and "
    "remove or replace it. A smaller harness that does better is a good result.",
    "Free choice: the change you believe the evidence most strongly supports.",
]


def qa_digest(rollouts: list[dict], limit_calls: int = 3) -> str:
    """Per question (its passes together): type, the question, the executor's answers, RIGHT/wrong, cost, and
    what the harness's parts did on its first pass. Never the correct answer. Grouped by category, with
    accuracy per category and per question type first."""
    from inner.tasks import registry
    family = next((r.get("task") for r in rollouts if r.get("task")), "babyvision")
    make_task = lambda q: registry.make(family, q)          # noqa: E731  (any QA family)
    by_q: dict[int, list[dict]] = {}
    crashed = 0
    for r in rollouts:
        if r.get("crashed"):
            crashed += 1
            continue
        by_q.setdefault(r["task_id"], []).append(r)
    tasks = {q: make_task(q) for q in by_q}
    cat_acc: dict[str, list] = {}
    sub_acc: dict[str, list] = {}
    for q, rs in by_q.items():
        for r in rs:
            cat_acc.setdefault(tasks[q].question.category, []).append(r["best_score"] > 0.5)
            sub_acc.setdefault(r.get("subtype", "?"), []).append(r["best_score"] > 0.5)
    head = ["Accuracy by category: " + "; ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(cat_acc.items())),
            "Accuracy by question type: " + "; ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(sub_acc.items()))]
    if crashed:
        head.append(f"({crashed} rollouts CRASHED (no reply from the endpoint) - excluded)")
    out, last_cat = [], None
    for q in sorted(by_q, key=lambda q: (tasks[q].question.category, tasks[q].subtype, q)):
        rs, t = sorted(by_q[q], key=lambda r: r.get("pass", 0)), tasks[q]
        if t.question.category != last_cat:
            last_cat = t.question.category
            out.append(f"### {last_cat}")
        answers = ", ".join("RIGHT (answer not shown)" if r["best_score"] > 0.5 else f"{str(r.get('answer'))[:40]!r} wrong" for r in rs)
        calls = sum(r.get("model_calls", r["turns"]) for r in rs) / len(rs)
        mins = sum(r.get("wall_s", 0) for r in rs) / len(rs) / 60
        failed = sum(1 for r in rs for sc in r.get("subagent_calls") or [] if str(sc.get("reply", "")).startswith("sub-agent call failed"))
        out.append(f"- q{q} [{t.subtype}] answers: {answers}; {calls:.1f} model calls, {mins:.0f} min, tool images "
                   f"{sum(r['images_shown'] for r in rs) / len(rs):.1f}{f', {failed} sub-agent call(s) FAILED' if failed else ''}\n"
                   f"    question: {t.question.question.replace(chr(10), ' ')[:160]}")
        wrong = [r for r in rs if r["best_score"] <= 0.5 and r.get("final_text")]
        if wrong:
            out.append(f"    end of a wrong reply: ...{wrong[0]['final_text'][-200:].replace(chr(10), ' ')}")
        elif len(by_q) > 30:
            continue                      # many questions: the harness's steps are shown where it failed
        r = wrong[0] if wrong else rs[0]
        flat = lambda x, n: " ".join(str(x).split())[:n]
        for c in [c for c in r.get("calls", [])][:limit_calls]:
            out.append(f"    turn {c['turn']} {c['tool']} -> {flat(c['head'], 110)}")
        for sc in (r.get("subagent_calls") or [])[:2]:
            out.append(f"    sub-agent {sc['name']} asked {flat(sc['request'], 70)!r} -> {flat(sc['reply'], 100)!r}")
        for e in [e for e in (r.get("middleware_events") or []) if e.get("said") or e.get("error")][:2]:
            out.append(f"    middleware {e['middleware']}.{e['hook']} -> "
                       f"{(e.get('said') or ('ERROR ' + str(e.get('error'))))[:120]!r}")
        if r.get("challenges"):
            out.append(f"    answer challenged {r['challenges']} time(s) before acceptance")
    text = "\n".join(head + out)
    return text if len(text) <= 60000 else text[:60000] + "\n(digest truncated)"


# Harness-level patterns from the agent literature: a vocabulary, like the visual taxonomy, not a checklist.
HARNESS_PATTERNS = [
    ("self-consistency", "sample several independent answers and take the majority", "Wang et al. 2022"),
    ("verifier / critic", "a second pass that checks a candidate answer against the evidence before it is accepted",
     "Cobbe et al. 2021; Shinn et al. 2023 (Reflexion)"),
    ("self-refine", "draft, critique, revise", "Madaan et al. 2023"),
    ("multi-agent debate", "several agents argue for answers and converge", "Du et al. 2023"),
    ("plan-and-solve", "a planner decomposes, a solver executes the steps", "Wang et al. 2023"),
    ("specialist routing", "route each input to an instruction set or agent specialised for its type", "mixture-of-experts style"),
    ("procedural checklist", "a fixed protocol the agent must follow and report on", "prompting literature"),
    ("tool-use gating", "rules for when to look or call a tool, and when to stop", "ReAct; Toolformer"),
    ("abstain / recheck trigger", "detect low confidence and spend extra budget only then", "selective prediction"),
]


def patterns_text() -> str:
    return "\n".join(f"- {n}: {w} ({src})" for n, w, src in HARNESS_PATTERNS)


BRAINSTORM_INSTRUCTION = (
    "For this call only, do NOT write a harness. Map the space first. List 8-10 DISTINCT dimensions along "
    "which a harness for this task could change - any part of the design space, at any level (what the "
    "executor sees, what it can call, how its work is checked, how it is organised, how it spends its budget, "
    "or something none of these words cover). Which parts a harness needs depends on the task: judge every "
    "kind of part - prompt, tool, skill, middleware, sub-agent - by what the evidence on THESE questions says "
    "it would fix. Look at the archive: dimensions that no earlier candidate touched are worth listing when the "
    "evidence gives a reason to expect they matter, even if they are unusual - but nothing has to be tried "
    "just because it is new, and nothing has to be kept just because it is elaborate. For each dimension give: the measured "
    "weakness it targets (cite questions or rollouts), the mechanism that would carry it, how it differs from "
    "what the archive already tried, and which harness to build it on - \"incumbent\", \"seed\", an archive "
    "id, or a list of up to three archive ids whose parts should be combined (e.g. parts that helped different "
    "question types). Also list the parts each dimension would add or change, in these words: prompt, skill, "
    "auto-tool (runs before the first turn), invoked-tool (the executor calls it), sub-agent, on_start, after_tool, "
    "before_answer, before_model, memory, budget. Rank them by the gain you expect on these questions; between two of similar promise, "
    "prefer the less tested. Return a single ```json block: {\"dimensions\": [{\"dimension\": \"...\", \"weakness\": "
    "\"...\", \"mechanism\": \"...\", \"difference\": \"...\", \"parent\": \"incumbent\", \"parts\": [\"...\"]}, ...]}"
)


def build_messages_qa(*, incumbent_pkg: Path, incumbent_rollouts: list[dict], examples: list[dict],
                      rejects: list[dict], library: dict, history: list[dict], focus: str,
                      parent_pkg: Path | None = None, parent_label: str = "incumbent", coverage: str = "",
                      mode: str = "propose") -> list[dict]:
    from outer.genome.harness_spec import to_proposer_format

    def img(b: bytes) -> dict:
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}

    parent_pkg = parent_pkg or incumbent_pkg
    par_spec = to_proposer_format(package_as_spec(parent_pkg))
    from inner.tasks import registry
    family = next((r.get("task") for r in incumbent_rollouts if r.get("task")), "babyvision")
    make_task = lambda q: registry.make(family, q)          # noqa: E731
    fam = registry.module(family)
    family_note = getattr(fam, "PROPOSER_NOTE", "")
    title = getattr(fam, "title", family)                    # a custom family's name, not its directory
    cats = sorted({make_task(r["task_id"]).question.category for r in incumbent_rollouts if "task_id" in r})
    n_types = len({r.get("subtype") for r in incumbent_rollouts})
    scope = (f"BabyVision: {n_types} question types in {len(cats)} categories - {', '.join(cats)}" if len(cats) > 1
             else f"BabyVision, {cats[0] if cats else 'Visual Tracking'}")
    if family_note:
        scope = f"{title}: {n_types} question types"
    parts: list[dict] = [{"type": "text", "text": (
        f"# Task family: one image, one question ({scope})\n\n"
        + (f"{family_note}\n\n" if family_note else
           "Each rollout is one question: the executor sees the image and the question text below it, and "
           "answers with \\boxed{}. ")
        + "Example questions from the set your harness is judged on, each with how the incumbent harness's "
        "executor answered it:")}]
    for e in examples:
        parts.append({"type": "text", "text": (
            f"## q{e['task_id']} [{e['subtype']}] - incumbent answered {str(e.get('answer'))[:60]!r}: "
            f"{'RIGHT' if e['correct'] else 'wrong'}\n{e['text']}")})
        parts.append(img(e["png"]))
    inc_card = ""
    if Path(parent_pkg).resolve() != Path(incumbent_pkg).resolve():
        card = Path(incumbent_pkg) / "STRUCTURE.md"
        inc_card = (f"## The incumbent (what your harness must beat), as a structure card\n"
                    f"{card.read_text()[:4000] if card.exists() else '(no card)'}\n\n")
    tail = ("Return one harness as a single JSON object in a ```json fenced block." if mode == "propose"
            else BRAINSTORM_INSTRUCTION)
    parts.append({"type": "text", "text": (
        f"## The harness you start from: {parent_label} (verbatim, in the format you write)\n"
        f"```json\n{json.dumps(par_spec, indent=1)[:14000]}\n```\n\n"
        f"{inc_card}"
        f"## Incumbent rollouts (the same questions your harness will be run on)\n{qa_digest(incumbent_rollouts)}\n\n"
        f"## Archive: every candidate so far, what it was made of, and what happened to it\n{coverage or '(empty)'}\n\n"
        f"## Rejected proposals, with the reason each was rejected\n"
        f"{json.dumps(rejects, indent=1)[:6000] if rejects else '(none yet)'}\n\n"
        f"## Library: harnesses and operations accepted on OTHER tasks\n"
        f"{json.dumps(library, indent=1)[:5000] if library.get('harnesses') or library.get('operations') else '(empty)'}\n\n"
        f"## Vocabulary 1 - visual operations from the thinking-with-images literature (not a checklist)\n"
        f"{taxonomy_text(exclude_vista=True)}\n\n"
        f"## Vocabulary 2 - harness-level patterns from the agent literature (not a checklist)\n{patterns_text()}\n\n"
        f"## Your focus for this proposal\n{focus}\n\n" + tail)})
    return [{"role": "system", "content": (OUTER / "harness" / "system.md").read_text()},
            {"role": "user", "content": parts}]


def brainstorm(*, usage: Usage, **dossier) -> tuple[list[dict], str]:
    """One call per round: the proposer lists and ranks the dimensions worth testing next."""
    messages = build_messages_qa(focus="(map the space - see the instruction below)", mode="brainstorm", **dossier)
    for attempt in range(2):
        try:
            reply = chat(PROPOSER, messages, max_tokens=12000, usage=usage,
                         timeout=float(os.environ.get("EVH_PROPOSER_TIMEOUT", "3600")))
        except LLMError as exc:
            return [], f"brainstorm transport failure: {exc}"[:300]
        text = reply.get("content") or ""
        try:
            dims = parse_spec(text).get("dimensions") or []
            dims = [d for d in dims if isinstance(d, dict) and str(d.get("dimension", "")).strip()]
            if dims:
                return dims, ""
            raise ValueError("no dimensions")
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError) as exc:
            messages = messages + [{"role": "assistant", "content": text[:12000]},
                                   {"role": "user", "content": f"That was not the JSON asked for ({exc}). Return it again."}]
    return [], "brainstorm returned unparseable JSON twice"


def parse_spec(text: str) -> dict:
    m = re.search(r"```json\s*(\{.*\})\s*```", text, re.S)
    raw = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    return json.loads(raw)


def propose(task, *, usage: Usage, family: str = "discovery", **dossier) -> tuple[HarnessSpec | None, str]:
    """Returns (spec, error). Retries once if the reply is not parseable JSON. On the QA family a reply with
    "inherit_from_parent" is merged onto the parent harness it was written against."""
    messages = build_messages_qa(**dossier) if family == "qa" else build_messages(task, **dossier)
    parent_pkg = dossier.get("parent_pkg") or dossier.get("incumbent_pkg")
    for attempt in range(2):
        try:
            reply = chat(PROPOSER, messages, max_tokens=24000, usage=usage, timeout=float(os.environ.get("EVH_PROPOSER_TIMEOUT", "3600")))
        except LLMError as exc:
            return None, f"proposer transport failure: {exc}"[:300]
        text = reply.get("content") or ""
        try:
            d = parse_spec(text)
            if family == "qa" and d.get("inherit_from_parent"):
                from outer.genome.harness_spec import merge_patch, to_proposer_format
                d = merge_patch(to_proposer_format(package_as_spec(Path(parent_pkg))), d)
            spec = HarnessSpec.from_json(d, family=family)
            spec.params["parent"] = dossier.get("parent_label", "incumbent")
            return spec, ""
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            messages = messages + [{"role": "assistant", "content": text[:20000]},
                                   {"role": "user", "content": f"That was not one valid JSON object ({exc}). "
                                                               "Return the harness again as a single ```json block."}]
    return None, "proposer returned unparseable JSON twice"
