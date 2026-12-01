"""Reading the rollouts, not the package: where a harness's parts actually acted, and a short account of what each
declared part did - for the gate (the questions a component acted on) and for the proposer (dead parts,
idle tools, sub-agents the executor repurposed).

A part's IDLE output is the one it gives on most questions (a routing note like "no route; solve directly", a tool's
"INACTIVE; use the original image"): giving it is not acting - a tool can run on every question and act on few.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import yaml


INACTIVE = ("inactive", "not applicable", "unavailable", "skipped", "not detected", "no route", "does not apply",
            "use the original", "solve from the original", "solve directly", "nothing to report", "no action")


def _mask_question(s: str, question: str) -> str:
    """Remove the parts of an output that only repeat the question (a 'Question cue: ...' echo)."""
    from difflib import SequenceMatcher
    for _ in range(3):
        if len(question) < 20 or len(s) < 20:
            break
        m = SequenceMatcher(None, s, question, autojunk=False).find_longest_match(0, len(s), 0, len(question))
        if m.size < 20:
            break
        s = s[:m.a] + "<question>" + s[m.a + m.size:]
    return s


def _key(text, question: str = "") -> str:
    """An output's identity for idle detection: its whole text, whitespace-normalised, with echoes of the question
    removed - an output with a fixed opening and a question-specific rest ('STATUS OK ... EXPECTED ANSWER: 4') is not
    idle."""
    return _mask_question(" ".join(str(text).split()), question)[:2000]


def _prefix(text) -> str:
    return " ".join(str(text).split())[:40]


def _is_idle(ident: tuple, text, question: str, idle: set) -> bool:
    """Idle: the same whole output on most questions, or a common opening that SAYS it did nothing ('Trace routing
    inactive for this non-route question; solve from the original image. Image size=424x600 ...' differs on every
    question only by echoed numbers). A common opening alone is not enough: 'Counted 7 objects' is information."""
    if ("full",) + ident + (_key(text, question),) in idle:
        return True
    return ("prefix",) + ident + (_prefix(text),) in idle and any(w in str(text).lower() for w in INACTIVE)


def _question(r: dict) -> str:
    t = r.get("transcript") or []
    return " ".join(str(t[0].get("text", "")).split("\n\n")[0].split()) if t else ""


def _events(r: dict) -> list[dict]:
    """The middleware events, with what a before_model hook wrote into the context recovered from the transcript for
    rollouts recorded before the runtime logged it (its notes were not in the event, only its return value)."""
    evs = [dict(e) for e in r.get("middleware_events") or []]
    old = {e["middleware"] for e in evs if e.get("hook") == "before_model" and "notes" not in e and not e.get("said")}
    if old:
        notes = {}
        for m in r.get("transcript") or []:
            txt = str(m.get("text", ""))
            for name in old:
                if m.get("role") == "user" and txt.startswith(f"[{name}] "):
                    notes.setdefault(name, []).append(txt[len(name) + 3:])
        for e in evs:
            if e.get("hook") == "before_model" and e["middleware"] in notes and notes[e["middleware"]]:
                e["said"] = notes[e["middleware"]].pop(0)
    return evs


def idle_outputs(rolls: list[dict]) -> tuple[set, set]:
    """(tool outputs, middleware notes) given on more than half of the rollouts without an image: idle states."""
    ok = [r for r in rolls if not r.get("crashed")]
    calls, said = Counter(), Counter()
    for r in ok:
        q = _question(r)
        for c in r.get("calls", []):
            if c["tool"] not in ("LoadSkill", "ask_subagent") and not c.get("n_images"):
                calls[("full", c["tool"], _key(c.get("head", ""), q))] += 1
                calls[("prefix", c["tool"], _prefix(c.get("head", "")))] += 1
        for e in _events(r):
            if e.get("said") and not e.get("images") and not e.get("subagent_calls"):
                said[("full", e["middleware"], e["hook"], _key(e["said"], q))] += 1
                said[("prefix", e["middleware"], e["hook"], _prefix(e["said"]))] += 1
    half = 0.5 * max(1, len(ok))
    return {k for k, v in calls.items() if v > half}, {k for k, v in said.items() if v > half}


def acted(r: dict, idle_calls: set, idle_said: set) -> bool:
    if r.get("images_shown", 0) > 0 or r.get("subagent_calls") or r.get("challenges"):
        return True
    q = _question(r)
    for c in r.get("calls", []):
        if c["tool"] in ("LoadSkill", "ask_subagent") or c.get("n_images") or not _is_idle((c["tool"],), c.get("head", ""), q, idle_calls):
            return True
    for e in _events(r):
        if e.get("images") or e.get("subagent_calls") or e.get("dropped") or e.get("pinned"):
            return True
        if e.get("said") and not _is_idle((e["middleware"], e["hook"]), e["said"], q, idle_said):
            return True
    return False


def fired_questions(rolls: list[dict]) -> set:
    """Questions on which the harness's own parts did something other than idle."""
    idle_calls, idle_said = idle_outputs(rolls)
    return {int(r["task_id"]) for r in rolls if not r.get("crashed") and acted(r, idle_calls, idle_said)}


def declared(pkg: Path) -> dict:
    agent = yaml.safe_load((Path(pkg) / "agent.yaml").read_text())
    tools = [yaml.safe_load((Path(pkg) / t["yaml_path"]).read_text())["name"] for t in agent.get("tools") or []]
    skills = {}
    for s in agent.get("skills") or []:
        md = (Path(pkg) / s / "SKILL.md").read_text()
        skills[Path(s).name] = (md.split("---", 2)[-1] if md.startswith("---") else md).strip()[:120]
    mws = [m["params"]["name"] for m in agent.get("middlewares") or [] if "GeneratedMiddleware" in str(m.get("import", ""))]
    return {"tools": tools, "skills": skills, "middlewares": mws, "subagents": [a["name"] for a in agent.get("subagents") or []]}


def _norm(ans) -> str:
    return "".join(ch for ch in str(ans).lower() if ch.isalnum())


def influence(rolls: list[dict], inc: list[dict], acted_only: bool = True) -> tuple[int, int, int, int]:
    """On the questions where the harness's parts acted (or, acted_only=False, where they did not): (questions,
    answer differed from the incumbent's on the same seed, of those now right, of those now wrong). Two samples
    differ by chance too, so the rate where the parts did NOT act is the noise floor to compare with."""
    fired = fired_questions(rolls)
    inc_by = {r["seed"]: r for r in inc if not r.get("crashed")}
    n = diff = right = wrong = 0
    for r in rolls:
        if r.get("crashed") or (int(r["task_id"]) in fired) != acted_only or r["seed"] not in inc_by:
            continue
        n += 1
        o = inc_by[r["seed"]]
        if _norm(r.get("answer")) != _norm(o.get("answer")):
            diff += 1
            right += r["best_score"] > o["best_score"]
            wrong += r["best_score"] < o["best_score"]
    return n, diff, right, wrong


def usage_summary(pkg: Path, rolls: list[dict], inc: list[dict] | None = None) -> str:
    """One paragraph for the archive: what each declared part did in these rollouts."""
    d = declared(pkg)
    ok = [r for r in rolls if not r.get("crashed")]
    idle_calls, idle_said = idle_outputs(ok)
    parts = [f"acted on {len(fired_questions(ok))}/{len(ok)} questions"]
    if inc:
        q, diff, right, wrong = influence(ok, inc)
        q0, diff0, _, _ = influence(ok, inc, acted_only=False)
        parts.append(f"where it acted, the answer differed from the incumbent's on {diff}/{q} ({right} now right, {wrong} now wrong)"
                     + (f"; where it did not act, on {diff0}/{q0} (sampling noise)" if q0 else ""))
    if d["subagents"]:
        by = Counter(sc["name"] for r in ok for sc in r.get("subagent_calls") or [])
        by_exec = sum(c.get("subagent_calls", 0) for r in ok for c in r.get("calls", []) if c["tool"] == "ask_subagent")
        dead = [a for a in d["subagents"] if not by[a]]
        parts.append(f"sub-agents {len(d['subagents'])} declared, {len(d['subagents']) - len(dead)} called"
                     + (f" (never: {', '.join(dead)})" if dead else "")
                     + f", {sum(by.values())} calls of which {by_exec} by the executor itself")
    if d["skills"]:
        loads = sum(1 for r in ok for c in r.get("calls", []) if c["tool"] == "LoadSkill")
        parts.append(f"skills {len(d['skills'])} declared, loaded {loads} times in "
                     f"{sum(1 for r in ok if any(c['tool'] == 'LoadSkill' for c in r.get('calls', [])))}/{len(ok)} rollouts")
    for t in d["tools"]:
        runs = [(c, _question(r)) for r in ok for c in r.get("calls", []) if c["tool"] == t]
        idle = sum(1 for c, q in runs if not c.get("n_images") and _is_idle((t,), c.get("head", ""), q, idle_calls))
        runs = [c for c, _ in runs]
        errs = sum(1 for c in runs if str(c.get("head", "")).startswith("tool error"))
        parts.append(f"tool {t}: {len(runs)} runs, {idle} idle, {sum(c.get('n_images', 0) for c in runs)} images"
                     + (f", {errs} errors" if errs else ""))
    for m in d["middlewares"]:
        ev = [(e, _question(r)) for r in ok for e in _events(r) if e.get("middleware") == m]
        spoke = sum(1 for e, q in ev if (e.get("said") and not _is_idle((m, e["hook"]), e["said"], q, idle_said))
                    or e.get("dropped") or e.get("pinned"))
        ev = [e for e, _ in ev]
        parts.append(f"middleware {m}: fired {len(ev)}, non-idle notes {spoke}"
                     + (f", errors {sum(1 for e in ev if e.get('error'))}" if any(e.get("error") for e in ev) else ""))
    saves = sum((r.get("memory_ops") or {}).get("saves", 0) for r in ok)
    loads = sum((r.get("memory_ops") or {}).get("loads", 0) for r in ok)
    if saves or loads:
        parts.append(f"visual memory: {saves} saves, {loads} loads")
    ch = sum(r.get("challenges", 0) for r in ok)
    if ch:
        parts.append(f"answers challenged {ch} times")
    return "; ".join(parts)[:700]
