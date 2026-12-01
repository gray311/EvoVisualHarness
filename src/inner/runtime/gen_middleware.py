"""Middleware written by the proposer: Python hooks on the rollout loop, behind the same sandbox as
generated tools (inner/runtime/custom_tool.py: static gate, import whitelist, restricted builtins).

A generated middleware defines any of three hooks:

    on_start(ctx)                 -> str | None   before the executor's first turn. May show images
                                                  (ctx.show), consult sub-agents, and return a note
                                                  that is added to the executor's first input.
    after_tool(ctx, name, result) -> str | None   after each tool the executor calls. A returned
                                                  string is added as a framework note.
    before_answer(ctx, answer)    -> str | None   when the executor replies without a tool call (its
                                                  answer). None accepts it; a string is sent back as a
                                                  challenge and the executor gets another turn, if the
                                                  call budget allows (at most 2 challenges per rollout).
    before_model(ctx, view)       -> str | None   before EVERY executor model call: context management.
                                                  `view` lists the images in context (view.images()) and can
                                                  drop or pin them or add a note; ctx.show() re-shows images,
                                                  e.g. a frame recalled from visual memory (ctx.memory_load).
    on_frame(ctx, t, n)           -> None         frame-stream tasks only: called for every frame t of n as it
                                                  arrives, with NO model call; ctx.observation() is frame t. What
                                                  the harness keeps (ctx.memory_save) is all it has of the frame.

Hooks may take long only through sub-agent calls. A hook's OWN computation is bounded (HOOK_COMPUTE_S);
the time it spends waiting on sub-agent calls is not counted against it (one call at high effort takes
minutes, and each is already bounded by the call budget and the API timeout), with a hard wall-clock cap
(HOOK_WALL_S) behind both. A hook that exceeds either is stopped: its context is cancelled, so it can
no longer spend budget or show images, and the rollout continues without it. Any error or timeout is a
no-op - a broken middleware must never break a rollout.
"""
from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

from inner.runtime import custom_tool
from inner.runtime.context import clip
from inner.runtime.middleware import Middleware

HOOKS = ("on_start", "after_tool", "before_answer", "before_model", "on_frame")
HOOK_COMPUTE_S = 120.0      # the hook's own work (pixel processing, string building)
HOOK_WALL_S = 3600.0        # everything, sub-agent waits included
MAX_CHALLENGES = 2


class GeneratedMiddleware(Middleware):
    generated = True

    def __init__(self, py_path: str = "", name: str = "", root: str | Path | None = None):
        path = Path(root or ".") / py_path
        self.name = name or path.stem
        self.ns = custom_tool.load_namespace(path.read_text(), self.name, HOOKS, kind="middlewares")
        self.hooks = {h: self.ns[h] for h in HOOKS if callable(self.ns.get(h))}

    def call(self, hook: str, ctx, *args) -> dict:
        """Run one hook under the sandbox's guard. Returns {"out": text or None, "error": text or None};
        an absent, silent or failing hook has out None (a failure is recorded, never raised)."""
        fn = self.hooks.get(hook)
        if fn is None:
            return {"out": None, "error": None}
        box: dict = {}

        def target():
            try:
                box["out"] = fn(ctx, *args)
            except Exception:
                box["err"] = traceback.format_exc(limit=3)[-900:]

        busy = getattr(ctx, "subagent_busy", None) or (lambda: 0.0)
        t0, busy0 = time.time(), busy()
        t = threading.Thread(target=target, daemon=True)
        t.start()
        while True:
            t.join(0.5)
            if not t.is_alive():
                break
            wall = time.time() - t0
            own = wall - (busy() - busy0)
            if own > HOOK_COMPUTE_S or wall > HOOK_WALL_S:
                if getattr(ctx, "_cancel", None) is not None:
                    ctx._cancel["cancelled"] = True
                return {"out": None, "error": f"hook stopped: {own:.0f}s of its own computation, {wall:.0f}s in all "
                                              f"(limits {HOOK_COMPUTE_S:.0f}s / {HOOK_WALL_S:.0f}s)"}
        if "err" in box:
            return {"out": None, "error": ("tool error: " + box["err"])[:600]}
        out = box.get("out")
        if out is None or str(out) in ("", "None"):
            return {"out": None, "error": None}
        return {"out": clip(out if isinstance(out, str) else repr(out), 4000), "error": None}
