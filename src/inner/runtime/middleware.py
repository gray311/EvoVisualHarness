"""Built-in middlewares a harness may list in agent.yaml (HarnessTTT's `middlewares:` section).

Same shape as HarnessTTT's NexAU middlewares - a `before_model` hook that may append a framework
message - plus one hook HarnessTTT does not need: `after_tool`, which lets a visual harness attach
a view automatically after an evaluation instead of waiting to be asked. Whether to look, and
when, is part of a visual workflow, so it is a component the proposer can switch on or off.

Every middleware fails open: an error means "no change", never a broken rollout.
"""
from __future__ import annotations



class Middleware:
    def before_model(self, session, messages: list[dict]) -> list[dict] | None:
        return None

    def after_tool(self, ctx, tool_name: str, result: str) -> None:
        return None


class BudgetReminderMiddleware(Middleware):
    """HarnessTTT's budget_reminder: tell the agent when few evaluations remain."""

    def __init__(self, remind_from_left: int = 3):
        self.remind_from_left = int(remind_from_left)

    def before_model(self, session, messages):
        try:
            left = session.budget_left()
            if left > self.remind_from_left:
                return None
            text = (f"Evaluation budget exhausted. Best combined_score so far is {session.best:.6g}. "
                    "Call finish now.") if left <= 0 else (
                    f"Only {left} evaluation(s) left. Best combined_score so far is {session.best:.6g}. "
                    "Make the remaining evaluations count, then finish.")
            return [*messages, {"role": "user", "content": f"[framework] {text}"}]
        except Exception:
            return None


class AutoViewMiddleware(Middleware):
    """After every evaluate_solution, attach the task's default render of the new state."""

    def __init__(self, which: str = "current"):
        self.which = "best" if which == "best" else "current"

    def after_tool(self, ctx, tool_name, result):
        try:
            if tool_name == "evaluate_solution":
                img = ctx.render_default(self.which)
                if img is not None:
                    ctx.show(img, f"auto-view: {self.which} solution after evaluation")
        except Exception:
            return None


class TurnReminderMiddleware(Middleware):
    """QA tasks: tell the executor when few turns remain before it must answer."""

    def __init__(self, remind_from_left: int = 2):
        self.remind_from_left = int(remind_from_left)

    def before_model(self, session, messages):
        try:
            left = session.turns_left()
            if left > self.remind_from_left or left <= 1:      # the last turn has its own instruction
                return None
            return [*messages, {"role": "user", "content": (
                f"[framework] {left} turn(s) left, including this one. Give your final answer in "
                "\\boxed{} before the limit.")}]
        except Exception:
            return None


class AutoToolMiddleware(Middleware):
    """QA tasks: run one of the harness's own tools before the executor's first turn and show its
    output with the question. When to look, and with what, is part of a visual workflow; the
    proposer chooses the tool and its arguments (params: tool, args)."""

    def __init__(self, tool: str = "", args: dict | None = None):
        self.tool, self.args = str(tool), dict(args or {})

    def on_start(self, run_tool):
        try:
            return run_tool(self.tool, self.args)
        except Exception:
            return None


REGISTRY: dict[str, type[Middleware]] = {
    "budget_reminder": BudgetReminderMiddleware,
    "auto_view": AutoViewMiddleware,
    "turn_reminder": TurnReminderMiddleware,
    "auto_tool": AutoToolMiddleware,
}


def build(entries: list[dict] | None, root=None) -> list[Middleware]:
    out = []
    for e in entries or []:
        key = str(e.get("import", "")).split(":")[-1]
        if key == "GeneratedMiddleware":
            # proposer-written hooks; a package that does not load is a validation failure, so this raises
            from inner.runtime.gen_middleware import GeneratedMiddleware
            out.append(GeneratedMiddleware(root=root, **(e.get("params") or {})))
            continue
        name = {"BudgetReminderMiddleware": "budget_reminder", "AutoViewMiddleware": "auto_view",
                "TurnReminderMiddleware": "turn_reminder",
                "AutoToolMiddleware": "auto_tool"}.get(key, e.get("name", key))
        cls = REGISTRY.get(name)
        if cls is None:
            continue   # an unknown middleware is skipped, as NexAU would fail to import it
        try:
            out.append(cls(**(e.get("params") or {})))
        except TypeError:
            out.append(cls())
    return out
