"""Load and run proposer-generated tools: custom_tools/<name>.py, each defining `run(ctx, args)`.

Follows HarnessTTT's inner/harness/tools/custom_runtime.py: one dispatcher for every generated
tool, a static gate over the AST, an import whitelist, restricted builtins, and every exception
trapped - a crashing generated tool must never kill a rollout.

The gate's central rule is that generated code may not touch any attribute or name beginning
with an underscore. That single rule closes `ctx._s` (the session behind the audited surface),
`__class__`/`__subclasses__` escapes and `__builtins__` lookups at once.
"""
from __future__ import annotations

import ast
import builtins
import importlib
import threading
import traceback
from pathlib import Path
from typing import Any, Callable

IMPORT_WHITELIST = {"math", "json", "itertools", "collections", "functools", "statistics", "heapq",
                    "random", "re", "numpy", "scipy", "cmath", "bisect", "dataclasses", "typing"}
FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
                   "getattr", "setattr", "delattr", "input", "breakpoint", "memoryview", "exit", "quit"}
SAFE_BUILTINS = ("abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float",
                 "format", "frozenset", "hasattr", "hash", "int", "isinstance", "iter", "len", "list",
                 "map", "max", "min", "next", "pow", "range", "repr", "reversed", "round", "set",
                 "slice", "sorted", "str", "sum", "tuple", "zip", "Exception", "ValueError",
                 "TypeError", "KeyError", "IndexError", "ZeroDivisionError", "ArithmeticError",
                 "RuntimeError", "StopIteration", "True", "False", "None", "print", "chr", "ord")
TOOL_TIMEOUT_S = 20.0


class GateError(ValueError):
    pass


def static_gate(source: str, required: tuple[str, ...] = ("run",)) -> None:
    """Reject generated code that could reach anything outside the audited surface. `required`: the
    code must define at least one of these functions (a tool: run; a middleware: one of its hooks)."""
    _answer_table_gate(source)
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise GateError(f"syntax error: {exc}") from exc
    has_run = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in required:
            has_run = True
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                if n.split(".")[0] not in IMPORT_WHITELIST:
                    raise GateError(f"import of {n!r} is not allowed")
            if isinstance(node, ast.ImportFrom) and node.level:
                raise GateError("relative imports are not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise GateError(f"access to private attribute {node.attr!r} is not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise GateError(f"use of {node.id!r} is not allowed")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            raise GateError(f"call to {node.func.id}() is not allowed")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise GateError("global/nonlocal is not allowed")
    if not has_run:
        raise GateError("generated code must define " + " or ".join(f"{r}(...)" for r in required))


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in IMPORT_WHITELIST:
        raise ImportError(f"import of {name!r} is not allowed in generated tools")
    mod = importlib.import_module(name)
    return mod if fromlist else importlib.import_module(name.split(".")[0])


def load_namespace(source: str, name: str, required: tuple[str, ...], kind: str = "custom_tools") -> dict:
    """Gate, then execute generated code in a restricted namespace; return the namespace."""
    static_gate(source, required)
    safe = {k: getattr(builtins, k) for k in SAFE_BUILTINS if hasattr(builtins, k)}
    safe["__import__"] = _guarded_import
    namespace: dict[str, Any] = {"__builtins__": safe, "__name__": f"{kind}.{name}"}
    exec(compile(source, f"<{kind}/{name}.py>", "exec"), namespace)  # noqa: S102 - gated above
    return namespace


def load(source: str, name: str = "tool") -> Callable:
    namespace = load_namespace(source, name, ("run",))
    fn = namespace.get("run")
    if not callable(fn):
        raise GateError("run is not callable")
    return fn


def run_guarded(fn: Callable, ctx, args: dict, timeout: float = TOOL_TIMEOUT_S) -> str:
    """Call a generated tool; any exception or a timeout becomes a text error the executor sees."""
    box: dict[str, Any] = {}

    def target():
        try:
            box["out"] = fn(ctx, args if isinstance(args, dict) else {})
        except Exception:
            box["err"] = traceback.format_exc(limit=3)[-900:]

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return f"tool error: timed out after {timeout:.0f}s"
    if "err" in box:
        return f"tool error: {box['err']}"
    out = box.get("out")
    if out is None:
        return "ok"
    return out if isinstance(out, str) else repr(out)[:4000]


def load_file(path: Path) -> Callable:
    return load(path.read_text(), path.stem)


def _answer_table_gate(source: str) -> None:
    """Reject answer tables: a dict literal whose keys are all large integers (image fingerprints,
    question ids). Measured: a BabyVision candidate mapped pixel-sum fingerprints of the selection
    images to their answers and scored 82% in-loop by recall. Recognising specific instances is
    memorisation, not a visual tool, and scores nothing on unseen questions."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Dict) and len(node.keys) >= 2 and all(
                isinstance(k, ast.Constant) and isinstance(k.value, int) and not isinstance(k.value, bool)
                and abs(k.value) >= 1000 for k in node.keys):
            raise GateError("answer table: a dict keyed by large integer constants (instance fingerprints or ids) "
                            "- per-instance memorisation is forbidden")
