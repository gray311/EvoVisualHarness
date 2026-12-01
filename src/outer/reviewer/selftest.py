"""Cheap validation: everything that can be checked about a candidate without running the executor.

Four checks:

* runs        - the package materialises, loads, and every generated tool passes the static gate
                and its own self-test without raising or timing out (HarnessTTT's
                validate_harness + selftest do the same for generated tools);
* degenerate  - a tool that shows images must show DIFFERENT images for two different states.
                A view that does not depend on the state carries no information about it;
* affordable  - bounded images per call and bounded latency. Visual steps are the expensive
                ones ("prohibitively expensive compared to its textual counterpart", survey §2.4);
* duplicate   - a package byte-identical to one already evaluated is not a new candidate.

Deliberately fixed and minimal: a screen that evolved alongside its candidates could drift
toward passing them.

Generated middleware is self-tested on two questions with sub-agents stubbed; on frame-stream families the whole stream
goes through on_frame first, frame by frame and in order, as in a rollout, so state that grows over the stream is
exercised before any rollout.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from inner.runtime import custom_tool
from inner.runtime.context import Session, ToolContext
from inner.runtime.runner import load_harness
from inner.tasks.discovery import DiscoveryTask
from outer.genome.harness_spec import HarnessSpec
from outer.compiling.materialize import materialize, package_hash

MAX_IMAGES_PER_CALL = 6
MAX_TOOL_SECONDS = 15.0


@dataclass
class Validation:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    package: Path | None = None
    hash: str = ""
    tool_report: dict = field(default_factory=dict)


def _selftest(fn, ctx: ToolContext, session: Session, args: dict) -> tuple[str, list, float]:
    session.shown = []
    t0 = time.time()
    out = custom_tool.run_guarded(fn, ctx, dict(args), timeout=MAX_TOOL_SECONDS)
    return out, list(session.shown), time.time() - t0


def validate(spec: HarnessSpec, task: DiscoveryTask, dest: Path, programs: tuple[str, str],
             known_hashes: set[str]) -> Validation:
    problems = spec.problems()
    if problems:
        return Validation(False, problems)
    try:
        materialize(spec, dest)
        harness = load_harness(dest)
    except Exception as exc:
        return Validation(False, [f"does not load: {type(exc).__name__}: {exc}"[:400]], dest)
    v = Validation(True, [], dest, package_hash(dest))
    if v.hash in known_hashes:
        v.ok = False
        v.reasons.append("duplicate of a package already evaluated")
        return v
    sessions = []
    for prog in programs:
        s = Session(task, program=prog)
        if s.last is None or not s.last.payload:
            s = Session(task)      # fall back to the seed if the alternative state did not evaluate
        sessions.append(s)
    for t in spec.custom_tools:
        fn = harness.bindings[t.name]
        rep: dict = {}
        images = []
        for i, s in enumerate(sessions):
            out, shown, dt = _selftest(fn, ToolContext(s), s, t.selftest_args)
            rep[f"state{i}"] = {"seconds": round(dt, 2), "images": len(shown), "head": out[:160]}
            if out.startswith("tool error"):
                v.ok = False
                v.reasons.append(f"{t.name}: self-test failed on state {i}: {out[:300]}")
                break
            if len(shown) > MAX_IMAGES_PER_CALL:
                v.ok = False
                v.reasons.append(f"{t.name}: shows {len(shown)} images in one call (max {MAX_IMAGES_PER_CALL})")
            if dt > MAX_TOOL_SECONDS * 0.8:
                v.ok = False
                v.reasons.append(f"{t.name}: too slow ({dt:.1f}s per call)")
            images.append([np.asarray(ToolContext(s).pixels(img), dtype=np.int16) for img, _ in shown])
        if v.ok and len(images) == 2 and images[0] and images[1]:
            a, b = images[0][0], images[1][0]
            same = a.shape == b.shape and float(np.abs(a - b).mean()) < 0.5
            if same and sessions[0].program != sessions[1].program:
                v.ok = False
                v.reasons.append(f"{t.name}: degenerate - shows the same image for two different states")
        v.tool_report[t.name] = rep
    return v


def validate_qa(spec: HarnessSpec, dest: Path, question_ids: tuple[int, int], known_hashes: set[str],
                task_name: str = "babyvision") -> Validation:
    """The same four checks for a one-image question task. Each custom tool is self-tested on two
    different questions; a tool whose output (text and images) is identical for both carries no
    information about the image."""
    from inner.runtime.qa import QASession, QAToolContext
    from inner.tasks import registry
    make_task = lambda q: registry.make(task_name, q)       # noqa: E731  (any QA family)

    problems = spec.problems(family="qa")
    if problems:
        return Validation(False, problems)
    try:
        materialize(spec, dest, family="qa")
        harness = load_harness(dest)
    except Exception as exc:
        return Validation(False, [f"does not load: {type(exc).__name__}: {exc}"[:400]], dest)
    v = Validation(True, [], dest, package_hash(dest))
    if v.hash in known_hashes:
        v.ok = False
        v.reasons.append("duplicate of a package already evaluated")
        return v
    sessions = [QASession(make_task(q)) for q in question_ids]
    # generated middleware: every hook it defines runs on both questions, with sub-agents stubbed
    from inner.runtime.gen_middleware import GeneratedMiddleware
    for mw in [m for m in harness.middlewares if isinstance(m, GeneratedMiddleware)]:
        for i, q in enumerate(question_ids):
            s = QASession(make_task(q), subagents=dict(harness.subagents), stub_subagents=True, max_turns=12)
            s.question_png = make_task(q).image_bytes()
            ctx = QAToolContext(s)
            from inner.runtime.qa import ContextView
            from inner.runtime.runner import _image_message
            # a frame-stream task: the WHOLE stream first, frame by frame and in order, as in a rollout, so that what
            # a hook accumulates over the stream is exercised
            streamed = hasattr(s.task, "frames") and "on_frame" in mw.hooks
            if streamed:
                from inner.runtime.context import Img
                frames = s.task.frames()
                s.frames_total = len(frames)
                for t, fr in enumerate(frames, 1):
                    s._obs, s.frame_index = Img(fr), t
                    t0 = time.time()
                    out = custom_tool.run_guarded(lambda c, a, h=mw.hooks["on_frame"]: h(c, *a["args"]), ctx,
                                                  {"args": [t, len(frames)]}, timeout=MAX_TOOL_SECONDS)
                    if out.startswith("tool error"):
                        v.ok = False
                        v.reasons.append(f"middleware {mw.name}.on_frame: failed at frame {t} of {len(frames)} on question {i}: {out[:300]}")
                        break
                    if time.time() - t0 > MAX_TOOL_SECONDS * 0.8:
                        v.ok = False
                        v.reasons.append(f"middleware {mw.name}.on_frame: too slow")
                        break
                    if len(s.shown) > MAX_IMAGES_PER_CALL:
                        v.ok = False
                        v.reasons.append(f"middleware {mw.name}.on_frame: shows {len(s.shown)} images (max {MAX_IMAGES_PER_CALL})")
                    s.shown = []
                s._obs, s.frame_index = None, 0
            obs = ctx.observation()
            fake = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                    _image_message([(ctx.crop(obs, (0, 0, 0.5, 0.5)), "view a")], ["some_tool"]),
                    _image_message([(obs, "view b")], ["other_tool"])]
            for hook, args in (("on_start", ()), ("after_tool", ("some_tool", "ok")),
                               ("before_answer", ("The answer is \\boxed{A}",)),
                               ("before_model", (ContextView(fake, 2, 9),)), ("on_frame", (1, 8))):
                if hook not in mw.hooks or (hook == "on_frame" and streamed):
                    continue
                t0 = time.time()
                out = custom_tool.run_guarded(lambda c, a, h=mw.hooks[hook]: h(c, *a["args"]), ctx,
                                              {"args": list(args)}, timeout=MAX_TOOL_SECONDS)
                if out.startswith("tool error"):
                    v.ok = False
                    v.reasons.append(f"middleware {mw.name}.{hook}: failed on question {i}: {out[:300]}")
                if time.time() - t0 > MAX_TOOL_SECONDS * 0.8:
                    v.ok = False
                    v.reasons.append(f"middleware {mw.name}.{hook}: too slow")
                if len(s.shown) > MAX_IMAGES_PER_CALL:
                    v.ok = False
                    v.reasons.append(f"middleware {mw.name}.{hook}: shows {len(s.shown)} images (max {MAX_IMAGES_PER_CALL})")
                s.shown = []
        if not v.ok:
            return v
    for t in spec.custom_tools:
        fn = harness.bindings[t.name]
        rep: dict = {}
        outs = []
        for i, s in enumerate(sessions):
            ctx = QAToolContext(s)
            s.shown = []
            t0 = time.time()
            out = custom_tool.run_guarded(fn, ctx, dict(t.selftest_args), timeout=MAX_TOOL_SECONDS)
            dt, shown = time.time() - t0, list(s.shown)
            rep[f"question{i}"] = {"seconds": round(dt, 2), "images": len(shown), "head": out[:160]}
            if out.startswith("tool error"):
                v.ok = False
                v.reasons.append(f"{t.name}: self-test failed on question {i}: {out[:300]}")
                break
            if len(shown) > MAX_IMAGES_PER_CALL:
                v.ok = False
                v.reasons.append(f"{t.name}: shows {len(shown)} images in one call (max {MAX_IMAGES_PER_CALL})")
            if dt > MAX_TOOL_SECONDS * 0.8:
                v.ok = False
                v.reasons.append(f"{t.name}: too slow ({dt:.1f}s per call)")
            outs.append((out, [np.asarray(ctx.pixels(img), dtype=np.int16) for img, _ in shown]))
        if v.ok and len(outs) == 2:
            (ta, ia), (tb, ib) = outs
            same_imgs = len(ia) == len(ib) and all(a.shape == b.shape and float(np.abs(a - b).mean()) < 0.5
                                                   for a, b in zip(ia, ib))
            if ta == tb and same_imgs:
                v.ok = False
                v.reasons.append(f"{t.name}: degenerate - the same output for two different questions")
        v.tool_report[t.name] = rep
    return v
