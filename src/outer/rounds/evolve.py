"""The outer loop for one task family: propose -> validate -> roll out -> gate -> accept, round after round.

One round (question-answering families; discovery families run k paired seeds instead of questions):
  1. Plan. With ``dimensions_mode`` the proposer brainstorms the dimensions it would explore and ranks them; the round
     takes the top ones (``exploit``), then picks the rest by maximal marginal relevance against the archive (``mmr``),
     keeping slots for dimensions built on an archived parent (``other_parents``) and for novel ideas. Without it,
     fixed focus hints rotate.
  2. Propose. Each dimension becomes one candidate, written as a patch over its parent (the incumbent, an archived
     candidate, or several parents combined).
  3. Validate. Cheap checks (outer.reviewer.selftest) refuse what cannot run, is degenerate, too costly or a
     duplicate; with ``novelty`` a judge rates each candidate's mechanism and audits its code - a candidate whose code
     emits a conclusion that does not depend on the image is refused.
  4. Roll out. Every survivor runs on the gate questions, beside a fresh measurement of the incumbent in the same
     batch; a survivor that shows the executor images also runs as its evidence twin.
  5. Gate. A candidate is accepted when it beats the incumbent on paired questions (one-sided sign test at ``alpha``)
     and, if it shows images, when it beats its twin (it relies on them). With ``targeted`` a part is judged on the
     questions where it acted, with two confirmation passes for small scopes, and its net loss elsewhere is bounded.
  6. Crossover (``crossover``): the round's two best candidates are combined into one more candidate.
  7. Accept at most one candidate per round - the best by mean gain - into the incumbent and the visual harness
     library. Every candidate joins the archive with what its parts did in the rollouts; every reject keeps its reason.

State is checkpointed after every round (state.json), so a killed job resumes rather than restarting.
"""
from __future__ import annotations

import json
import shutil
import statistics as st
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor   # proposals only; rollouts use processes
from pathlib import Path

from inner.runtime.llm import Usage
from inner.runtime.pool import run_rollouts as _pool_run_rollouts
from inner.tasks.discovery import DiscoveryTask
from outer.compiling.materialize import package_hash
from outer.genome.harness_spec import family_of
from outer.library import Library
from outer.proposing.propose import FOCI, FOCI_QA, brainstorm, propose
from outer.reviewer.selftest import validate, validate_qa
from outer.reward.evidence import assess, by_seed


class SystemicFailure(RuntimeError):
    """Most of a batch crashed for one reason (an exhausted API budget, revoked credentials, an endpoint outage):
    the round's measurements would be noise, so the round is abandoned unrecorded and the job stops. The state on
    disk stays at the last completed round; rerunning resumes there."""


SPENT = Counter()      # executor rollouts this run has made (evidence twins included); kept in state.json


def run_rollouts(jobs, parallel):
    """The pool, with a check: when more than half of a batch crashed, nothing about the candidates was measured,
    so the round stops instead of recording crashes as results."""
    SPENT["rollouts"] += len(jobs)
    recs = _pool_run_rollouts(jobs, parallel)
    crashed = [r for r in recs if r.get("crashed")]
    if recs and len(crashed) > 0.5 * len(recs):
        err, n = Counter(str(r.get("error"))[:160] for r in crashed).most_common(1)[0]
        raise SystemicFailure(f"{len(crashed)}/{len(recs)} rollouts crashed; most common error ({n}x): {err}")
    return recs


class _QATask:
    """What the loop needs of a one-image question task: a family name for the rollout pool."""

    def __init__(self, name: str = "babyvision"):
        self.name = name


def _contact_sheet(frames, max_side: int):
    """All frames of a stream side by side (4 per row), for the proposer to see the whole sequence."""
    from PIL import Image
    w, h = frames[0].size
    cols = min(4, len(frames))
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), "white")
    for i, f in enumerate(frames):
        sheet.paste(f, ((i % cols) * w, (i // cols) * h))
    sheet.thumbnail((max(max_side, 1024), max(max_side, 1024)))
    return sheet


def qa_examples(rollouts: list[dict], per_subtype: int = 1, max_side: int = 768) -> list[dict]:
    """A few selection questions to SHOW the proposer, one per subtype, preferring ones the
    incumbent got wrong - with the incumbent's answer and right/wrong, never the correct answer."""
    import io
    from inner.tasks import registry
    by: dict[str, list[dict]] = {}
    for r in rollouts:
        if not r.get("crashed"):
            by.setdefault(r.get("subtype", "?"), []).append(r)
    out = []
    if len(by) > 8:                       # the whole benchmark: one image per type, kept small
        max_side = min(max_side, 512)
    for subtype in sorted(by):
        rs, seen = [], set()
        for r in sorted(by[subtype], key=lambda r: (r["best_score"], r["task_id"])):
            if r["task_id"] not in seen and len(rs) < per_subtype:      # distinct questions, not passes
                seen.add(r["task_id"])
                rs.append(r)
        for r in rs:
            t = registry.make(r.get("task", "babyvision"), r["task_id"])
            # a frame stream is shown whole (all frames in one sheet): the proposer must see what the harness gets
            im = _contact_sheet(t.frames(), max_side) if hasattr(t, "frames") else t.image()
            im.thumbnail((max(max_side, 1024) if hasattr(t, "frames") else max_side,) * 2)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            out.append({"task_id": t.task_id, "subtype": subtype, "text": t.question.question[:600],
                        "png": buf.getvalue(), "answer": r.get("answer"), "correct": r["best_score"] > 0.5})
    return out


def rollouts(pkg: Path, task: DiscoveryTask, seeds: list[int], evals: int, parallel: int,
             blank: bool = False) -> list[dict]:
    return run_rollouts([(str(pkg), task.name, sd, evals, blank) for sd in seeds], parallel)


def batch(jobs: list[tuple[Path, int, bool]], task: DiscoveryTask, evals: int,
          parallel: int) -> dict[Path, list[dict]]:
    """Run many (package, seed, blank) rollouts in one process pool; group the records by package."""
    recs = run_rollouts([(str(p), task.name, sd, evals, bl) for p, sd, bl in jobs], parallel)
    out: dict[Path, list[dict]] = {}
    for (p, _, _), r in zip(jobs, recs):
        out.setdefault(p, []).append(r)
    return out


def mean_of(rs: list[dict]) -> float | None:
    v = list(by_seed(rs).values())
    return st.mean(v) if v else None


def evolve(task_name: str, *, out: Path, seed_pkg: Path, rounds: int = 3, proposals: int = 4,
           k: int = 6, evals: int = 20, parallel: int = 12, alpha: float = 0.125,
           library_root: Path | None = None, incumbent_rollouts: Path | None = None,
           qa_split: str = "selection", qa_passes: int = 1, dimensions_mode: bool = False,
           archive_from: list[Path] | None = None, mmr: float | None = None, crossover: bool = False,
           exploit: int = 0, examples_per_type: int = 1, other_parents: int = 0,
           feedback_split: str | None = None, feedback_passes: int = 1, novelty: bool = False,
           targeted: bool = False, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    family = family_of(task_name)
    if family == "qa":
        # units are questions: the selection split, one pass; held-out questions are never seen here
        from inner.tasks import registry
        seeds_for = registry.module(task_name).seeds_for
        task, seeds = _QATask(task_name), seeds_for(qa_split, qa_passes)
        # with a feedback split, the proposer studies the incumbent on THOSE questions, and the gate decides
        # on `seeds` alone, whose questions it never sees one by one
        fb_seeds = seeds_for(feedback_split, feedback_passes) if feedback_split else None
    else:
        task, seeds = DiscoveryTask(task_name), list(range(k))
    usage = Usage()
    library = Library(library_root or out.parent / "library")
    state_path = out / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        SPENT["rollouts"] = state.get("executor_rollouts", 0)
        log(f"resuming from round {state['round']}")
    else:
        SPENT["rollouts"] = 0
        inc_dir = out / "incumbent_r0"
        shutil.copytree(seed_pkg, inc_dir)
        if incumbent_rollouts:
            # Round 0 only measures the seed harness. A run_harness result for the same harness, task
            # and budget is that measurement already; reuse its first k seeds rather than repeat it.
            prior = json.loads(Path(incumbent_rollouts).read_text())
            assert prior["task"] == task_name and prior["evals"] == evals, "incumbent rollouts do not match"
            inc_roll = [r for r in prior["rollouts"] if r["seed"] in seeds]
            log(f"round 0: reusing {len(inc_roll)} seed-harness rollouts from {incumbent_rollouts}")
        else:
            log(f"round 0: measuring the seed harness on {len(seeds)} rollouts")
            inc_roll = rollouts(inc_dir, task, seeds, evals, parallel)
        state = {"task": task_name, "round": 0, "incumbent": str(inc_dir), "incumbent_rollouts": inc_roll,
                 "incumbent_mean": mean_of(inc_roll), "rejects": [], "history": [], "hashes": [],
                 "accepted": []}
        state["hashes"].append(package_hash(inc_dir))
        if family == "qa" and fb_seeds:
            log(f"round 0: measuring the seed harness on {len(fb_seeds)} feedback rollouts")
            state["incumbent_feedback"] = rollouts(inc_dir, task, fb_seeds, evals, parallel)
        if family == "qa" and archive_from:
            import_archive(state, [Path(x) for x in archive_from], inc_roll, log)
        state["executor_rollouts"] = SPENT["rollouts"]
        state_path.write_text(json.dumps(state, indent=1))
    log(f"incumbent mean {state['incumbent_mean']}")

    if family == "discovery":
        seed_res = task.evaluate(task.seed_program)
        seed_png = task.render(seed_res.payload)
    foci = FOCI_QA if family == "qa" else FOCI
    while state["round"] < rounds:
        r = state["round"] + 1
        t0 = time.time()
        inc_dir = Path(state["incumbent"])
        inc_roll = state["incumbent_rollouts"]
        best = max((x for x in inc_roll if not x.get("crashed")), key=lambda x: x["best_score"], default=None)
        if family == "qa":
            shown = state.get("incumbent_feedback") or inc_roll
            dossier = dict(incumbent_pkg=inc_dir, incumbent_rollouts=shown,
                           examples=qa_examples(shown, per_subtype=examples_per_type),
                           rejects=state["rejects"][-8:], library=library.for_task(task_name),
                           history=state["history"])
        else:
            best_res = task.evaluate(best["best_program"]) if best else None
            best_png = task.render(best_res.payload) if best_res and best_res.payload else None
            dossier = dict(incumbent_pkg=inc_dir, incumbent_rollouts=inc_roll, seed_png=seed_png, best_png=best_png,
                           state_example=task.state_of(seed_res.payload), rejects=state["rejects"][-8:],
                           library=library.for_task(task_name), history=state["history"])
        log(f"\n=== round {r}: proposing {proposals} candidates")
        if family == "qa" and dimensions_mode:
            # The proposer maps the space itself: one brainstorm call lists and ranks the dimensions worth
            # testing and the harness to build each on; the round's proposals take the top distinct ones.
            # We name no dimension and require no component type.
            dossier["coverage"] = coverage_text(state, out)
            dims, err = brainstorm(usage=usage, **dossier)
            if err:
                log(f"  brainstorm failed ({err}); falling back to the fixed focus rotation")
            seen_dims, plan = set(), []
            for d in dims:
                key = str(d.get("dimension", "")).strip().lower()[:80]
                if key and key not in seen_dims:
                    seen_dims.add(key)
                    plan.append(d)
            state.setdefault("brainstorms", []).append({"round": r, "dimensions": dims})
            if mmr is not None and other_parents:
                plan = plan + other_lineage_dims(plan, other_parents, state, out, inc_dir, log)
            if mmr is not None and len(plan) > proposals:
                plan = mmr_select(plan, proposals, state, out, inc_dir, mmr, log, exploit=exploit,
                                  other_parents=other_parents)
            for i, d in enumerate(plan[:proposals]):
                log(f"  dimension {i}: {str(d.get('dimension'))[:160]} | parent {d.get('parent')}"
                    + (f" | parts {d.get('parts')}" if d.get("parts") else ""))

            def job(i):
                if i < len(plan):
                    d = plan[i]
                    d.setdefault("_parent_key", "")
                    parent_label, parent_pkg = resolve_parents(d.get("parent", "incumbent"), state, out, inc_dir,
                                                               out / "_merged" / f"r{r}_{i}")
                    focus = (f"Dimension (chosen in this round's brainstorm): {d.get('dimension')}\n"
                             f"Weakness it targets: {d.get('weakness')}\nMechanism: {d.get('mechanism')}\n"
                             f"How it differs from the archive: {d.get('difference')}")
                else:
                    parent_label, parent_pkg, focus = "incumbent", inc_dir, foci[i % len(foci)]
                res = propose(task, usage=usage, family=family, focus=focus, parent_pkg=parent_pkg,
                              parent_label=parent_label, **dossier)
                if res[0] is not None:
                    res[0].params["dimension"] = str(plan[i].get("dimension"))[:200] if i < len(plan) else focus[:60]
                    if i < len(plan):
                        from outer.rounds.diversity import parts_set
                        res[0].params["change"] = sorted(parts_set(plan[i].get("parts")))
                        res[0].params["parent_key"] = plan[i].get("_parent_key", "")
                return res
            with ThreadPoolExecutor(max_workers=proposals) as pool:
                specs = list(pool.map(job, range(proposals)))
        else:
            with ThreadPoolExecutor(max_workers=proposals) as pool:
                specs = list(pool.map(lambda i: propose(task, usage=usage, family=family, focus=foci[i % len(foci)],
                                                        **dossier), range(proposals)))
        if family == "discovery":
            alt_program = best["best_program"] if best else task.seed_program
        else:
            # two selection questions of different subtypes, for the tools' self-tests
            from inner.tasks import registry
            task_id_of = registry.module(task_name).task_id_of
            qids = [task_id_of(q) for q in seeds]
            first = registry.make(task_name, qids[0])
            other = next((q for q in qids if registry.make(task_name, q).subtype != first.subtype), qids[-1])
            qa_pair = (qids[0], other)
        survivors = []
        for i, (spec, err) in enumerate(specs):
            if spec is None:
                log(f"  proposal {i}: FAILED - {err}")
                state["rejects"].append({"round": r, "name": f"proposal_{i}", "reason": err})
                continue
            dest = out / f"r{r}_{i}_{spec.name}"
            if family == "qa":
                v = validate_qa(spec, dest, qa_pair, set(state["hashes"]), task_name=task_name)
            else:
                v = validate(spec, task, dest, (task.seed_program, alt_program), set(state["hashes"]))
            if not v.ok:
                log(f"  {spec.name}: invalid - {'; '.join(v.reasons)[:300]}")
                state["rejects"].append({"round": r, "name": spec.name, "rationale": spec.rationale[:400],
                                         "reason": "validation: " + "; ".join(v.reasons)[:600]})
                continue
            state["hashes"].append(v.hash)
            try:
                from outer.rounds.structure import structure_text
                card = structure_text(dest, r, None, "being evaluated")
                (dest / "STRUCTURE.md").write_text(card)
                log(card)
            except Exception as exc:          # a card is documentation; it must never stop a round
                log(f"  (structure card failed: {exc})")
            log(f"  {spec.name}: valid ({len(spec.custom_tools)} custom tools, {len(spec.skills)} skills, "
                f"{len(getattr(spec, 'generated_middlewares', []))} generated middlewares, "
                f"{len(getattr(spec, 'subagents', []))} sub-agents, built on {spec.params.get('parent', 'incumbent')})")
            survivors.append((spec, dest))

        if family == "qa" and novelty and survivors:
            judged = novelty_judge([(spec, dest) for spec, dest in survivors], state, usage, log)
            kept = []
            for spec, dest in survivors:
                j = judged.get(_cid(dest), {})
                spec.params["novelty"] = j
                if j.get("hardcoded"):
                    log(f"  {spec.name}: REJECTED by the code audit - {str(j.get('hardcoded_reason'))[:200]}")
                    state["rejects"].append({"round": r, "name": spec.name, "rationale": spec.rationale[:400],
                                             "reason": "code audit: a conclusion that does not depend on the image - "
                                                       + str(j.get("hardcoded_reason"))[:300]})
                    continue
                kept.append((spec, dest))
            survivors = kept

        # every (candidate, seed) pair at once: the rollouts are API-bound, so one wide pool keeps a
        # round to about one rollout's wall time instead of one per candidate
        # Candidates that have any visual apparatus get their blanked rerun IN THE SAME BATCH as their
        # normal rollouts (one wait for the slowest rollout instead of two). Whether a blanked twin is
        # USED still depends on measured visual use, exactly as before; an unused twin is discarded.
        # A generated middleware counts as visual apparatus only if its code can touch the image (sub-agents
        # that see the question image see the task's input, which the evidence check never blanks).
        maybe_visual = [dest for spec, dest in survivors
                        if spec.custom_tools or spec.vista_tools or _mw_touches_image(spec)
                        or any(m.get("name") == "auto_view" for m in spec.middlewares)]
        # The incumbent is re-measured IN THE SAME BATCH, and candidates are gated against that fresh
        # measurement. Its stored rollouts are the ones it was selected on - the best of a round's
        # candidates - so they are biased upward (winner's curse). A fresh, simultaneous measurement is
        # the fair pairing.
        jobs = [(dest, s, False) for _, dest in survivors for s in seeds] + \
               [(dest, s, True) for dest in maybe_visual for s in seeds] + \
               [(inc_dir, s, False) for s in seeds]
        recs = run_rollouts([(str(p), task.name, sd, evals, bl) for p, sd, bl in jobs], parallel)
        cand_rolls: dict = {}
        early_blank: dict = {}
        inc_fresh: list = []
        for (p, _, bl), rec in zip(jobs, recs):
            if p == inc_dir and not bl:
                inc_fresh.append(rec)
                continue
            (early_blank if bl else cand_rolls).setdefault(p, []).append(rec)
        log(f"  incumbent re-measured: {mean_of(inc_fresh)} (stored: {state['incumbent_mean']})")
        inc_roll = inc_fresh
        if targeted:
            # a component that acts on one question type uses the image on few questions: any use counts
            need_blank = [dest for _, dest in survivors
                          if any(x["images_shown"] + x.get("visual_reads", 0) > 0 for x in cand_rolls[dest] if not x.get("crashed"))]
        else:
            need_blank = [dest for _, dest in survivors
                          if st.mean([x["images_shown"] + x.get("visual_reads", 0)
                                      for x in cand_rolls[dest] if not x.get("crashed")] or [0]) >= 0.5]
        blank_rolls = {d: early_blank[d] for d in need_blank if d in early_blank}
        missing = [d for d in need_blank if d not in blank_rolls]
        if missing:
            blank_rolls.update(batch([(dest, s, True) for dest in missing for s in seeds], task, evals, parallel))
        results = []
        for spec, dest in survivors:
            cand = cand_rolls[dest]
            blanked = blank_rolls.get(dest)
            ev = assess(cand, inc_roll, blanked, alpha=alpha)
            log(f"  {spec.name}: mean {mean_of(cand)} vs incumbent {mean_of(inc_roll)} (fresh) | {ev.cell} | {ev.reason}")
            results.append((spec, dest, cand, blanked, ev))
            (dest / "evaluation.json").write_text(json.dumps(
                {"evidence": ev.as_dict(), "rollouts": cand, "blanked": blanked}, indent=1))

        if family == "qa" and targeted and results:
            results = targeted_step(results, inc_roll, inc_dir, task, evals, parallel, alpha, log)
        if family == "qa":
            from outer.rounds.diversity import declared, exercised, signature, diversity
            seed_prompt = (out / "incumbent_r0" / "system.md").read_text()
            decls = []
            for spec, dest, cand, blanked, ev in results:
                dc = declared(dest, seed_prompt)
                decls.append(dc)
                state.setdefault("archive", []).append({
                    "id": dest.name.split("_")[0] + "_" + dest.name.split("_")[1], "name": spec.name, "path": str(dest),
                    "round": r, "parent": spec.params.get("parent", "incumbent"), "signature": signature(dc),
                    "by_subtype": by_subtype(cand, inc_roll), "change": spec.params.get("change", []),
                    "usage": _usage(dest, cand, inc_roll),
                    "mechanism": (spec.params.get("novelty") or {}).get("mechanism"),
                    "novelty": (spec.params.get("novelty") or {}).get("novelty"),
                    "closest_known": (spec.params.get("novelty") or {}).get("closest_known"),
                    "parent_key": spec.params.get("parent_key", ""),
                    "types": dc["types"], "exercised": exercised(cand), "mean": mean_of(cand), "cell": shown_cell(spec, ev.cell),
                    "fixes": ev.fixes, "breaks": ev.breaks, "passed_gate": ev.accept})
            dv = diversity(decls)
            log(f"  diversity this round: {dv['n_types']} component types {dv['types_present']}; "
                f"{dv['n_signatures']} distinct signatures; type entropy {dv['type_entropy_bits']} bits")
            if crossover:
                x = crossover_step(r, results, inc_roll, state, out, inc_dir, task, seeds, evals, parallel, alpha,
                                   usage, dossier, qa_pair, seed_prompt, log, judge=novelty)
                if x is not None:
                    if targeted:
                        x = targeted_step([x], inc_roll, inc_dir, task, evals, parallel, alpha, log)[0]
                    results.append(x)
        accepted = [x for x in results if x[4].accept]
        for spec, dest, cand, blanked, ev in results:
            if not ev.accept:
                state["rejects"].append({"round": r, "name": spec.name, "rationale": spec.rationale[:400],
                                         "cell": shown_cell(spec, ev.cell), "reason": ev.reason,
                                         "fixes": ev.fixes, "breaks": ev.breaks,
                                         "images_per_rollout": ev.images_per_rollout,
                                         "blank_drop": ev.blank_drop})
        round_rec = {"round": r, "proposed": proposals, "valid": len(survivors),
                     "incumbent_fresh_mean": mean_of(inc_roll),
                     "candidates": [{"name": s.name, "mean": mean_of(c), "cell": e.cell, "accept": e.accept,
                                     "fixes": e.fixes, "breaks": e.breaks, "p": round(e.p_helped, 4),
                                     "images_per_rollout": e.images_per_rollout, "blank_drop": e.blank_drop}
                                    for s, _, c, _, e in results]}
        if accepted:
            spec, dest, cand, blanked, ev = max(accepted, key=lambda x: x[4].mean_gain)
            tool_use: dict[str, int] = {}
            for x in cand:
                for name, n in (x.get("tool_counts") or {}).items():
                    tool_use[name] = tool_use.get(name, 0) + n
            library.add(task_name, dest, spec.to_json(), ev.as_dict(), mean_of(cand) or 0.0, tool_use)
            state.update(incumbent=str(dest), incumbent_rollouts=cand, incumbent_mean=mean_of(cand))
            if family == "qa" and fb_seeds:
                state["incumbent_feedback"] = rollouts(dest, task, fb_seeds, evals, parallel)
                log(f"  new incumbent measured on the feedback questions: {mean_of(state['incumbent_feedback'])}")
            state["accepted"].append({"round": r, "name": spec.name, "mean": mean_of(cand), "evidence": ev.as_dict()})
            round_rec["accepted"] = spec.name
            log(f"  ACCEPTED {spec.name}: new incumbent mean {state['incumbent_mean']}")
        else:
            round_rec["accepted"] = None
            # keep the newest measurement of the incumbent: the next round pairs against it
            state.update(incumbent_rollouts=inc_roll, incumbent_mean=mean_of(inc_roll))
            log("  no candidate accepted this round")
        round_rec["wall_s"] = round(time.time() - t0, 1)
        try:
            from outer.rounds.structure import write_run_structures
            state_path.write_text(json.dumps({**state, "history": state["history"] + [round_rec]}, indent=1))
            write_run_structures(out)
        except Exception as exc:
            log(f"  (structure cards failed: {exc})")
        state["history"].append(round_rec)
        state["round"] = r
        state["proposer_usage"] = usage.summary()
        state["executor_rollouts"] = SPENT["rollouts"]
        state_path.write_text(json.dumps(state, indent=1))
    return state



def _usage(dest: Path, cand: list[dict], inc: list[dict] | None = None) -> str:
    try:
        return usage_summary(dest, cand, inc)
    except Exception as exc:                  # documentation for the proposer; never stops a round
        return f"(usage summary failed: {type(exc).__name__})"


def resolve_parents(parent, state: dict, out: Path, inc_dir: Path, merged_dir: Path) -> tuple[str, Path]:
    """One parent label, or a list of them whose harnesses are combined (spec.merge_parents) into a package
    written to `merged_dir`, which the proposal then builds on."""
    labels = [str(x) for x in parent][:3] if isinstance(parent, list) else [str(parent)]
    resolved, seen = [], set()
    for lab in labels:
        got = resolve_parent(lab, state, out, inc_dir)
        if str(got[1]) not in seen:
            seen.add(str(got[1]))
            resolved.append(got)
    if len(resolved) == 1:
        return resolved[0]
    from outer.proposing.propose import package_as_spec
    from outer.genome.harness_spec import HarnessSpec, merge_parents, to_proposer_format
    from outer.compiling.materialize import materialize
    merged = merge_parents([to_proposer_format(package_as_spec(p)) for _, p in resolved], [lab for lab, _ in resolved])
    materialize(HarnessSpec.from_json(merged, family="qa"), merged_dir, family="qa")
    return " + ".join(lab for lab, _ in resolved), merged_dir


def resolve_parent(label: str, state: dict, out: Path, inc_dir: Path) -> tuple[str, Path]:
    """The harness a proposal builds on: the incumbent, the seed, or an archived candidate by id."""
    lab = label.strip().lower()
    if lab in ("seed", "incumbent_r0"):
        return "seed", out / "incumbent_r0"
    for a in state.get("archive", []):
        if lab in (a["id"].lower(), a["name"].lower()) and Path(a["path"]).exists():
            return f"archive {a['id']} ({a['name']})", Path(a["path"])
    return "incumbent", inc_dir


IMAGE_CALLS = ("observation(", "pixels(", "show(", "crop(", "draw_on(", "to_image(", "canvas(", "render_default(")


def _mw_touches_image(spec) -> bool:
    return any(any(k in m.code for k in IMAGE_CALLS) for m in getattr(spec, "generated_middlewares", None) or [])


def _has_visual(spec) -> bool:
    return bool(spec.custom_tools or spec.vista_tools or _mw_touches_image(spec)
                or any(m.get("name") == "auto_view" for m in spec.middlewares))


def shown_cell(spec, cell: str) -> str:
    """The evidence cell as the proposer reads it. The check is about visual apparatus; for a harness that adds
    no visual input it does not apply, and its generic label ("reluctance-or-text-only") would read as a fault."""
    if cell != "reluctance-or-text-only":
        return cell
    return "reluctance: its visual tools went unused" if _has_visual(spec) else "adds no visual input (check not applicable)"


# Archived candidates known to have memorised their selection questions (by name), and literal outputs known to be
# hard-coded conclusions: a candidate matching either is never imported as a parent - its score is partly memorised -
# and a seed harness carrying a marker is refused at preflight. Empty in a fresh install; the static answer-table gate
# and the code audit catch new cases.
EXCLUDE_IMPORT: tuple = ()
HARDCODED_MARKERS: tuple = ()


def import_archive(state: dict, runs: list[Path], seed_rollouts: list[dict], log=print) -> None:
    """Earlier runs on the same task and the same selection questions join the archive as possible parents: what
    each candidate was made of, what it used, its cost and outcome. Their fixed/broken counts are recomputed
    against the seed harness's rollouts on the same seeds, one reference for all of them. Generated code is
    re-checked by today's static gate; a candidate that fails it is not imported."""
    from inner.runtime import custom_tool
    from outer.rounds.diversity import declared, exercised, signature
    from outer.genome.harness_spec import HarnessSpec, to_proposer_format
    seed_by = {r["seed"]: r for r in seed_rollouts if not r.get("crashed")}
    for k, run in enumerate(runs, 1):
        st = json.loads((run / "state.json").read_text())
        accepted = {a["name"] for a in st.get("accepted", [])}
        seed_prompt = (run / "incumbent_r0" / "system.md").read_text()
        n = 0
        for pkg in sorted(run.glob("r*_*")):
            evp, spp = pkg / "evaluation.json", pkg / "spec.json"
            if not (evp.exists() and spp.exists() and (pkg / "agent.yaml").exists()) or any(x in pkg.name for x in EXCLUDE_IMPORT):
                continue
            sj = json.loads(spp.read_text())
            code_all = " ".join(t.get("code", "") for t in sj.get("custom_tools") or []) + \
                " ".join(m.get("code", "") for m in sj.get("generated_middlewares") or [])
            if any(mk in code_all for mk in HARDCODED_MARKERS):
                skipped = locals().get("skipped", 0) + 1
                continue
            try:
                for t in sj.get("custom_tools") or []:
                    custom_tool.static_gate(t["code"], ("run",))
                for m in sj.get("generated_middlewares") or []:
                    custom_tool.static_gate(m["code"], ("on_start", "after_tool", "before_answer", "before_model", "on_frame"))
            except custom_tool.GateError as exc:
                log(f"  not imported {pkg.name}: {exc}")
                continue
            spec = HarnessSpec.from_json(to_proposer_format(sj), family="qa")
            ev = json.loads(evp.read_text())
            cand = ev["rollouts"]
            a = {r["seed"]: r for r in cand if not r.get("crashed")}
            both = set(a) & set(seed_by)
            w = sum(a[x]["best_score"] > seed_by[x]["best_score"] for x in both)
            l = sum(a[x]["best_score"] < seed_by[x]["best_score"] for x in both)
            dc = declared(pkg, seed_prompt)
            rid = "_".join(pkg.name.split("_")[:2])
            state.setdefault("archive", []).append({
                "id": f"p{k}{rid}", "name": spec.name, "path": str(pkg), "round": f"{rid[1:]} of earlier run {k}",
                "parent": (sj.get("params") or {}).get("parent", "incumbent"), "signature": signature(dc),
                "types": dc["types"], "exercised": exercised(cand), "mean": mean_of(cand),
                "cell": shown_cell(spec, ev["evidence"]["cell"]), "fixes": w, "breaks": l, "vs": "the seed",
                "by_subtype": by_subtype(cand, seed_rollouts), "passed_gate": spec.name in accepted, "imported": True})
            state["hashes"].append(package_hash(pkg))
            n += 1
        log(f"  archive: imported {n} candidates of earlier run {k} ({run.name}) as p{k}r<round>_<i>")


def _arch_of_pkg(pkg: Path) -> frozenset:
    from outer.rounds.diversity import arch_set, declared
    try:
        return arch_set(declared(pkg)["types"])
    except Exception:
        return frozenset()


def mmr_select(plan: list[dict], k: int, state: dict, out: Path, inc_dir: Path, lam: float, log=print,
               exploit: int = 0, other_parents: int = 0) -> list[dict]:
    """Pick k of the brainstorm's dimensions by maximal marginal relevance: the proposer's rank (relevance)
    traded against structural novelty - the Jaccard distance between the harness a dimension would produce
    (its parent's parts plus the parts it changes) and the harnesses already picked this round or already tried
    in this run. No kind of part is required; the trade only discourages building the same shape twice."""
    from outer.rounds.diversity import arch_set, jaccard_distance, parts_set
    tried = [(arch_set(a.get("types")), frozenset(a.get("change") or []), str(a.get("parent_key", "")))
             for a in state.get("archive", []) if not a.get("imported")]
    n = len(plan)
    cands = []
    for i, d in enumerate(plan):
        labels = d.get("parent", "incumbent")
        labels = labels if isinstance(labels, list) else [labels]
        par, keys = frozenset(), []
        for lab in labels[:3]:
            lab_r, pkg = resolve_parent(str(lab), state, out, inc_dir)
            par |= _arch_of_pkg(pkg)
            keys.append(str(Path(pkg).resolve()))
        d["_parent_key"] = "+".join(sorted(keys))
        d["_other_lineage"] = str(Path(inc_dir).resolve()) not in keys
        cands.append((i, d, frozenset(par | parts_set(d.get("parts")))))

    def dist(c, o) -> float:
        # half the shape of the harness it would produce, half what it changes and on which parent
        change_c, change_o = parts_set(c[1].get("parts")), o[1]
        same_parent = c[1]["_parent_key"] == o[2]
        return 0.5 * jaccard_distance(c[2], o[0]) + 0.5 * (0.5 * (not same_parent) + 0.5 * jaccard_distance(change_c, change_o))

    chosen = []
    # exploitation slots: the proposer's top-ranked dimensions, whatever their shape
    for c in list(cands[:min(exploit, k)]):
        log(f"  exploit pick: rank {c[0]} '{str(c[1].get('dimension'))[:70]}' -> shape {sorted(c[2]) or ['prompt only']}")
        chosen.append(c)
        cands.remove(c)
    while cands and len(chosen) < k:
        def score(c):
            others = [(a, parts_set(dd.get("parts")), dd["_parent_key"]) for _, dd, a in chosen] + tried
            novelty = min((dist(c, o) for o in others), default=1.0)
            return (1 - lam) * (1 - c[0] / max(1, n)) + lam * novelty, novelty
        need_other = other_parents - sum(1 for _, dd, _ in chosen if dd["_other_lineage"])
        pool = cands
        if need_other > 0 and k - len(chosen) <= need_other:
            pool = [c for c in cands if c[1]["_other_lineage"]] or cands      # the reserved other-lineage slots
        best = max(pool, key=lambda c: score(c)[0])
        log(f"  MMR pick: rank {best[0]} '{str(best[1].get('dimension'))[:70]}' -> shape {sorted(best[2]) or ['prompt only']} "
            f"(novelty {score(best)[1]:.2f}{', other lineage' if best[1]['_other_lineage'] else ''})")
        chosen.append(best)
        cands.remove(best)
    return [d for _, d, _ in chosen]


def _cid(dest: Path) -> str:
    return "_".join(Path(dest).name.split("_")[:2])


NOVELTY_INSTRUCTION = """You judge a candidate harness for a visual question-answering executor. For the candidate below:
1. "mechanism": one concrete sentence on its central visual mechanism - what its code computes from the image
   or what it makes the executor or a sub-agent do (read the code, not the name).
2. "closest_known": the closest item among the KNOWN mechanisms listed (a visual operation, a harness pattern,
   or an archive id), or "none".
3. "novelty" 0-3: 0 = a known item applied as is; 1 = a known item with a task-specific twist; 2 = a combination
   or reframing a competent designer would rarely write; 3 = no counterpart among the known mechanisms.
4. "hardcoded": true only if the code emits a conclusion that does NOT depend on the image - a fixed answer,
   mapping or choice, typically behind a test of the question's wording (e.g. always "A-1, B-2, C-3", always
   "choose the upper-right inlet") or a claim of verification that no code performs; with "hardcoded_reason".
   Question-type routing, fixed instructions and parameters are NOT hardcoded.
Return one ```json block: {"judgements": [{"id": "...", "mechanism": "...", "closest_known": "...",
"novelty": 0, "hardcoded": false, "hardcoded_reason": ""}, ...]}"""


def static_digest(code: str) -> str:
    """For the audit: every test of the question's wording and every literal text the code returns or shows, with
    line numbers - where an image-independent conclusion would hide."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "(unparseable)"
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
            seg = ast.get_source_segment(code, node) or ""
            if "q" in seg or "question" in seg:
                out.append(f"  L{node.lineno} wording test: {seg[:160]}")
        if isinstance(node, ast.Return) and node.value is not None:
            lits = [n.value for n in ast.walk(node.value) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 12]
            if lits:
                out.append(f"  L{node.lineno} returns text: {' | '.join(l[:140] for l in lits)[:300]}")
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("show", "text"):
            lits = [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 3]
            if lits:
                out.append(f"  L{node.lineno} {node.func.attr}(): {' | '.join(l[:120] for l in lits)[:240]}")
    return "\n".join(sorted(set(out), key=lambda x: int(x.split()[0][1:])))[:8000] or "(none)"


def novelty_judge(cands: list, state: dict, usage, log=print) -> dict:
    """How new each candidate's visual mechanism is against what the proposer was shown and what the archive
    holds, and whether its code hard-codes a conclusion (the code audit). One call per candidate, in parallel,
    with the WHOLE code and a static digest of its wording tests and literal outputs - a hard-coded answer can sit
    anywhere in a long tool. Returns {candidate id: judgement}; a failed call judges nothing and rejects nothing."""
    from inner.runtime.llm import PROPOSER, LLMError, chat
    from outer.proposing.propose import parse_spec, patterns_text, taxonomy_text
    known = [f"- {a['id']} {a['name']}: {a.get('mechanism') or a.get('signature')}" for a in state.get("archive", [])][-40:]
    head = (f"{NOVELTY_INSTRUCTION}\n\n# KNOWN: visual operations\n{taxonomy_text(exclude_vista=True)[:6000]}\n\n"
            f"# KNOWN: harness patterns\n{patterns_text()}\n\n# KNOWN: the archive\n" + ("\n".join(known) or "(empty)"))

    def one(spec, dest):
        files = ([(f"tool {t.name}", t.code) for t in spec.custom_tools] +
                 [(f"middleware {m.name}", m.code) for m in getattr(spec, "generated_middlewares", [])])
        digest = "\n".join(f"# {name}\n{static_digest(code)}" for name, code in files) or "(no code)"
        body = "\n\n".join(f"# {name} (full code, numbered)\n" + "\n".join(f"{i + 1:4d} {l}" for i, l in enumerate(code.splitlines()))
                            for name, code in files)
        subs = "\n".join(f"# sub-agent {a.name}: {a.system_prompt[:800]}" for a in getattr(spec, "subagents", []))
        msg = (f"{head}\n\n# CANDIDATE {_cid(dest)} ({spec.name})\nrationale: {spec.rationale[:800]}\n"
               f"system prompt: {spec.system_prompt[:1500]}\n{subs}\n\n# STATIC DIGEST - check each wording test and "
               f"each literal conclusion: is the conclusion computed from image-derived values, or fixed?\n{digest}\n\n{body[:60000]}")
        try:
            reply = chat(PROPOSER, [{"role": "user", "content": msg}], max_tokens=8000, usage=usage,
                         timeout=float(__import__("os").environ.get("EVH_PROPOSER_TIMEOUT", "3600")))
            js = parse_spec(reply.get("content") or "").get("judgements") or []
            j = next((x for x in js if isinstance(x, dict)), None)
            return (j or {}) | {"id": _cid(dest)} if j else {}
        except (LLMError, ValueError, json.JSONDecodeError, AttributeError) as exc:
            log(f"  novelty judge failed on {_cid(dest)}: {str(exc)[:200]}")
            return {}

    with ThreadPoolExecutor(max_workers=max(1, len(cands))) as pool:
        got = list(pool.map(lambda c: one(*c), cands))
    out = {}
    for j in got:
        if j.get("id"):
            out[str(j["id"])] = j
            log(f"  novelty {j['id']}: {j.get('novelty')} | {str(j.get('mechanism'))[:150]} | closest: {str(j.get('closest_known'))[:60]}"
                + (f" | HARDCODED: {str(j.get('hardcoded_reason'))[:120]}" if j.get("hardcoded") else ""))
    return out


def other_lineage_dims(plan: list[dict], k: int, state: dict, out: Path, inc_dir: Path, log=print) -> list[dict]:
    """Quality-diversity lineages: when the brainstorm builds (almost) everything on the incumbent, add dimensions
    that continue the best candidates of OTHER architectures from this run - the elites of other niches - so a
    round keeps more than one lineage alive. The proposer still decides what to change on them."""
    from outer.rounds.diversity import arch_set
    have = sum(1 for d in plan if resolve_parent(str(d.get("parent", "incumbent") if not isinstance(d.get("parent"), list)
                                                     else d["parent"][0]), state, out, inc_dir)[1].resolve() != Path(inc_dir).resolve())
    need = max(0, k - have)
    if not need:
        return []
    inc_shape = _arch_of_pkg(inc_dir)
    best: dict = {}
    for a in state.get("archive", []):
        if a.get("imported") or a.get("mean") is None or Path(a["path"]).resolve() == Path(inc_dir).resolve():
            continue
        shape = arch_set(a.get("types"))
        if shape == inc_shape:
            continue
        if shape not in best or a["mean"] > best[shape]["mean"]:
            best[shape] = a
    # an idea judged novel (2+) that did not clearly hurt is kept alive first; then the best of other shapes
    novel = sorted([a for a in state.get("archive", []) if not a.get("imported") and (a.get("novelty") or 0) >= 2
                    and a.get("mean") is not None and Path(a["path"]).resolve() != Path(inc_dir).resolve()
                    and a.get("fixes", 0) >= a.get("breaks", 0)],
                   key=lambda a: (-(a.get("novelty") or 0), -a["mean"]))
    elites = (novel + [a for a in sorted(best.values(), key=lambda a: -a["mean"]) if a not in novel])[:need]
    out_dims = []
    for a in elites:
        bst = a.get("by_subtype") or {}
        out_dims.append({"dimension": (f"Develop the novel mechanism of {a['id']} {a['name']}: {str(a.get('mechanism'))[:160]}"
                                       if (a.get("novelty") or 0) >= 2 else
                                       f"Continue the {' + '.join(sorted(arch_set(a.get('types')))) or 'prompt-only'} lineage: "
                                       f"improve {a['id']} {a['name']}"),
                         "weakness": f"in-loop {a['mean']:.0%}; by question type (fixed/broken vs its incumbent): {bst}",
                         "mechanism": "the proposer's choice, starting from this harness",
                         "difference": "keeps a lineage other than the incumbent's alive", "parent": a["id"], "parts": []})
        log(f"  other-lineage dimension added: continue {a['id']} {a['name']} ({a['mean']:.0%})")
    return out_dims


def elites_text(state: dict) -> str:
    """The best candidate of each architecture (shape) in the archive."""
    from outer.rounds.diversity import arch_set
    best: dict = {}
    for a in state.get("archive", []):
        key = " + ".join(sorted(arch_set(a.get("types")))) or "prompt only"
        if a.get("mean") is not None and (key not in best or a["mean"] > best[key]["mean"]):
            best[key] = a
    if not best:
        return ""
    lines = ["Best candidate of each architecture so far (in-loop accuracy):"]
    for key, a in sorted(best.items(), key=lambda kv: -kv[1]["mean"]):
        lines.append(f"- [{key}] {a['id']} {a['name']}: {a['mean']:.0%}")
    return "\n".join(lines) + "\n\n"


def crossover_step(r, results, inc_roll, state, out, inc_dir, task, seeds, evals, parallel, alpha, usage, dossier,
                   qa_pair, seed_prompt, log, judge: bool = False):
    """In-round crossover: when two of the round's candidates beat the incumbent, the proposer combines them
    into one more candidate (their parts together, then patched), which is evaluated against the same fresh
    incumbent rollouts and gated with the others. Returns its result tuple, or None."""
    from outer.rounds.diversity import declared, exercised, signature
    from outer.reward.evidence import assess
    from outer.proposing.propose import propose
    from outer.reviewer.selftest import validate_qa
    pos = sorted([x for x in results if x[4].mean_gain > 0], key=lambda x: -x[4].mean_gain)[:2]
    if len(pos) < 2:
        log("  crossover: fewer than two candidates beat the incumbent - skipped")
        return None
    ids = ["_".join(x[1].name.split("_")[:2]) for x in pos]
    desc = "; ".join(f"{ids[i]} {x[0].name}: mean gain {x[4].mean_gain:+.3f}, {x[4].fixes} fixed / {x[4].breaks} broken, "
                     f"by question type {by_subtype(x[2], inc_roll)}" for i, x in enumerate(pos))
    focus = (f"CROSSOVER of this round's two best candidates. {desc}. Write ONE harness that keeps what each of them "
             "fixed: put their useful parts together, drop duplicated or conflicting parts, and route by question type "
             "where they help different types. Do not add anything neither of them had unless the combination needs it.")
    parent_label, parent_pkg = resolve_parents(ids, state, out, inc_dir, out / "_merged" / f"r{r}_x")
    spec, err = propose(task, usage=usage, family="qa", focus=focus, parent_pkg=parent_pkg, parent_label=parent_label,
                        **dossier)
    if spec is None:
        log(f"  crossover: proposal failed - {err}")
        return None
    spec.params["dimension"] = f"crossover of {ids[0]} + {ids[1]}"
    dest = out / f"r{r}_x_{spec.name}"
    v = validate_qa(spec, dest, qa_pair, set(state["hashes"]), task_name=task.name)
    if not v.ok:
        log(f"  crossover {spec.name}: invalid - {'; '.join(v.reasons)[:300]}")
        return None
    state["hashes"].append(v.hash)
    if judge:
        j = novelty_judge([(spec, dest)], state, usage, log).get(_cid(dest), {})
        spec.params["novelty"] = j
        if j.get("hardcoded"):
            log(f"  crossover {spec.name}: REJECTED by the code audit - {str(j.get('hardcoded_reason'))[:200]}")
            return None
    visual = _has_visual(spec)
    jobs = [(dest, s, False) for s in seeds] + ([(dest, s, True) for s in seeds] if visual else [])
    recs = run_rollouts([(str(p), task.name, sd, evals, bl) for p, sd, bl in jobs], parallel)
    cand = [rec for (p, _, bl), rec in zip(jobs, recs) if not bl]
    blanked = [rec for (p, _, bl), rec in zip(jobs, recs) if bl] or None
    vis_use = st.mean([x["images_shown"] + x.get("visual_reads", 0) for x in cand if not x.get("crashed")] or [0]) >= 0.5
    ev = assess(cand, inc_roll, blanked if vis_use else None, alpha=alpha)
    log(f"  crossover {spec.name} ({ids[0]} + {ids[1]}): mean {mean_of(cand)} vs incumbent {mean_of(inc_roll)} | "
        f"{ev.cell} | {ev.reason}")
    (dest / "evaluation.json").write_text(json.dumps({"evidence": ev.as_dict(), "rollouts": cand,
                                                     "blanked": blanked if vis_use else None}, indent=1))
    try:
        from outer.rounds.structure import structure_text
        (dest / "STRUCTURE.md").write_text(structure_text(dest, r, None, "crossover"))
    except Exception:
        pass
    dc = declared(dest, seed_prompt)
    state.setdefault("archive", []).append({
        "id": f"r{r}_x", "name": spec.name, "path": str(dest), "round": r, "parent": parent_label,
        "signature": signature(dc), "by_subtype": by_subtype(cand, inc_roll), "types": dc["types"], "usage": _usage(dest, cand, inc_roll),
        "mechanism": (spec.params.get("novelty") or {}).get("mechanism"), "novelty": (spec.params.get("novelty") or {}).get("novelty"),
        "closest_known": (spec.params.get("novelty") or {}).get("closest_known"),
        "exercised": exercised(cand), "mean": mean_of(cand), "cell": shown_cell(spec, ev.cell),
        "fixes": ev.fixes, "breaks": ev.breaks, "passed_gate": ev.accept})
    return (spec, dest, cand, blanked if vis_use else None, ev)


PASS = 10000


from outer.reward.trajectory import fired_questions, usage_summary  # noqa: E402  (idle outputs are not acting)


def targeted_step(results: list, inc_roll: list[dict], inc_dir: Path, task, evals: int, parallel: int, alpha: float,
                  log=print, confirm_below: int = 40, max_confirm: int = 3) -> list:
    """The gate for components that act on some question types only. Each candidate is judged on the questions
    where its parts acted (all questions for a prompt-only change), with the question as the unit; elsewhere it
    must not lose more than 2 questions net. When that scope is small (< confirm_below questions), the most
    promising candidates (net fixes >= 1) get 2 more passes there - candidate, incumbent, and the swapped-image
    twin - before the decision, so a component that fixes one type can still reach significance."""
    from dataclasses import replace
    plans = []
    for idx, (spec, dest, cand, blanked, ev) in enumerate(results):
        fired = fired_questions(cand)
        scope = fired or {int(r["task_id"]) for r in cand if not r.get("crashed")}
        a = assess([r for r in cand if r["task_id"] in scope], [r for r in inc_roll if r["task_id"] in scope],
                   [r for r in blanked if r["task_id"] in scope] if blanked else None, alpha=alpha)
        # ELSEWHERE - on the questions where its parts did not act - it may lose at most 2 questions net: a gain where
        # a part acts must not hide a loss its prompt or idle notes cause on the other questions.
        rest = assess([r for r in cand if r["task_id"] not in scope], [r for r in inc_roll if r["task_id"] not in scope],
                      None, alpha=alpha)
        plans.append((idx, scope, a, a.fixes - a.breaks, rest.fixes - rest.breaks))
    promising = sorted([pl for pl in plans if pl[3] >= 1 and pl[4] >= -2 and len(pl[1]) < confirm_below],
                       key=lambda pl: -pl[3])[:max_confirm]
    jobs, inc_q = [], set()
    for idx, scope, *_ in promising:
        spec, dest, cand, blanked, ev = results[idx]
        for q in scope:
            for ps in (1, 2):
                jobs.append((dest, ps * PASS + q, False))
                if blanked:
                    jobs.append((dest, ps * PASS + q, True))
            inc_q.add(q)
    jobs += [(Path(inc_dir), ps * PASS + q, False) for q in sorted(inc_q) for ps in (1, 2)]
    extra: dict = {}
    if jobs:
        log(f"  targeted confirmation: {len(promising)} candidates, {len(jobs)} extra rollouts on the questions where they acted")
        recs = run_rollouts([(str(pk), task.name, sd, evals, bl) for pk, sd, bl in jobs], parallel)
        for (pk, sd, bl), rec in zip(jobs, recs):
            extra.setdefault((str(Path(pk).resolve()), bl), []).append(rec)
    confirmed = {pl[0] for pl in promising}
    out = list(results)
    for idx, scope, a, net, onet in plans:
        spec, dest, cand, blanked, ev = results[idx]
        if idx in confirmed:
            key = str(Path(dest).resolve())
            c = [r for r in cand if r["task_id"] in scope] + extra.get((key, False), [])
            i = [r for r in inc_roll if r["task_id"] in scope] + extra.get((str(Path(inc_dir).resolve()), False), [])
            i = [r for r in i if r["task_id"] in scope]
            b = ([r for r in blanked if r["task_id"] in scope] + extra.get((key, True), [])) if blanked else None
            a = assess(c, i, b, alpha=alpha)
            (Path(dest) / "targeted.json").write_text(json.dumps({"scope": sorted(scope), "evidence": a.as_dict(),
                                                                 "extra": extra.get((key, False), []),
                                                                 "extra_twin": extra.get((key, True), [])}, indent=1))
        ok = a.accept and onet >= -2
        reason = (f"on the {len(scope)} questions where it acted{' (+2 passes)' if idx in confirmed else ''}: {a.reason}; "
                  f"elsewhere net {onet:+d}; overall {ev.fixes} fixed / {ev.breaks} broken"
                  + ("" if onet >= -2 else " - too many breaks where it did not act"))
        out[idx] = (spec, dest, cand, blanked, replace(ev, accept=ok, reason=reason, cell=a.cell, relied_on=a.relied_on,
                                                       blank_drop=a.blank_drop, p_relied=a.p_relied,
                                                       images_per_rollout=a.images_per_rollout, called=a.called))
        log(f"  targeted {spec.name}: {'ACCEPTABLE' if ok else 'no'} | {a.cell} | {reason[:230]}")
    return out


def by_subtype(cand: list[dict], inc: list[dict]) -> dict:
    """Per question type, paired by seed: [fixed, broken] against the incumbent (types with neither are left out)."""
    a = {r["seed"]: r for r in cand if not r.get("crashed")}
    b = {r["seed"]: r for r in inc if not r.get("crashed")}
    out: dict = {}
    for sd in set(a) & set(b):
        d = a[sd]["best_score"] - b[sd]["best_score"]
        if d:
            fb = out.setdefault(a[sd].get("subtype", "?"), [0, 0])
            fb[0 if d > 0 else 1] += 1
    return dict(sorted(out.items()))


def coverage_text(state: dict, out: Path) -> str:
    """The archive as the proposer sees it: every candidate's components, use, and outcome - plus how often
    each component type has been tried. Information, not instructions: nothing here asks for any type."""
    from outer.rounds.diversity import TYPES, declared, signature
    seed_prompt = (out / "incumbent_r0" / "system.md").read_text()
    lines = [elites_text(state) + f"- seed: {signature(declared(out / 'incumbent_r0', seed_prompt))} (the starting harness)"]
    counts = {t: 0 for t in TYPES}
    for a in state.get("archive", []):
        for t in a.get("types", []):
            counts[t] = counts.get(t, 0) + 1
        ex = a.get("exercised") or {}
        used = ", ".join(f"{k} {v}" for k, v in ex.items() if v and k != "crashed") or "nothing beyond answering"
        if ex.get("crashed"):
            used += f" ({ex['crashed']} rollouts crashed: no reply from the endpoint)"
        bst = a.get("by_subtype") or {}
        per = ("; by question type (fixed/broken): " + ", ".join(f"{k} +{v[0]}/-{v[1]}" for k, v in bst.items())) if bst else ""
        mech = f" Mechanism: {a['mechanism']} (novelty {a.get('novelty')}, closest known: {a.get('closest_known')})." if a.get("mechanism") else ""
        if a.get("usage"):
            mech += f" What its parts did in the rollouts: {a['usage']}."
        acc = f"{a['mean']:.0%}" if isinstance(a.get("mean"), (int, float)) else "not measured"
        lines.append(f"- {a['id']} {a['name']} (round {a['round']}, built on {a['parent']}): {a['signature']}.{mech} "
                     f"In rollouts, per question: {used}. In-loop accuracy {acc}; evidence check: "
                     f"{a['cell']}; {a['fixes']} fixes / {a['breaks']} breaks vs {a.get('vs', 'the incumbent')}{per}"
                     f"{'; passed the gate' if a.get('passed_gate') else ''}.")
    lines.append("Component types tried so far (number of candidates using each): "
                 + "; ".join(f"{t}: {c}" for t, c in counts.items()))
    return "\n".join(lines)
