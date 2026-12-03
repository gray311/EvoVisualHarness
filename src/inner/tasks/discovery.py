"""Discovery tasks: a description, one seed program, a verifier and a renderer.

The task definitions (objective, seed, verifier, default renderer) are in ``inner.tasks.discovery_problems``. Candidate
programs execute in a subprocess (``inner/evaluation/child.py``) under an RLIMIT_CPU budget, so a slow or hostile
program cannot stall the rollout that evaluates it.

``render`` is the task's DEFAULT view of an evaluated state. It is not privileged: an evolved harness may draw its own
views from the same state (see runtime/context.py) - on these tasks no benchmark supplies an image, so every view is one
the harness renders.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CHILD = Path(__file__).resolve().parents[1] / "evaluation" / "child.py"
os.environ.setdefault("MPLCONFIGDIR", os.environ.get("TMPDIR", "/tmp") + "/mpl")

from inner.tasks.discovery_external import (  # noqa: E402
    DISCOVERY_PY, DISCOVERY_ROOT, EXTERNAL_TASKS, ExternalTask)
from inner.tasks.discovery_problems import COMMON_RULES, TASKS  # noqa: E402

TASKS = {**TASKS, **EXTERNAL_TASKS}
FORBIDDEN = re.compile(r"\b(engibench|ceviche|autograd|subprocess|multiprocessing|socket|requests)\b")
CHILD_ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
SUPPORTED = ("cp26", "heilbronn11", "photonics2d", "thermoelastic2d", "beams2d", *EXTERNAL_TASKS)


@dataclass
class EvalResult:
    score: float
    valid: bool
    diagnostics: dict
    payload: dict | None
    error: str | None = None
    cpu_s: float = 0.0
    output_tail: str = ""

    def public(self) -> dict:
        """What the executor is told. The payload (numeric state) is reached through tools."""
        out = {"combined_score": round(float(self.score), 6), "validity": int(self.valid),
               "diagnostics": _jsonable(self.diagnostics), "cpu_s": round(self.cpu_s, 2)}
        if self.error:
            out["error"] = self.error
        if self.output_tail:
            out["program_output_tail"] = self.output_tail[-600:]
        return out


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return np.round(x.astype(float), 6).tolist()
    if isinstance(x, (np.floating, float)):
        return round(float(x), 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


@dataclass
class DiscoveryTask:
    name: str
    cpu_limit: int = 30
    wall_timeout: float = 300.0   # the CPU limit governs program cost; wall time only catches hangs,
                                  # and must never be reached because of contention on our side
    _impl: Any = field(init=False, repr=False)
    _cache: dict = field(init=False, repr=False, default_factory=dict)
    _lock: threading.Lock = field(init=False, repr=False, default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if self.name not in SUPPORTED:
            raise ValueError(f"unsupported task {self.name!r}; supported: {SUPPORTED}")
        self._impl = TASKS[self.name]()
        if isinstance(self._impl, ExternalTask) and not os.path.exists(DISCOVERY_PY):
            raise RuntimeError(
                f"{self.name} is scored by its benchmark's own evaluator, which needs the discovery interpreter at "
                f"{DISCOVERY_PY}. Run scripts/setup/setup_discovery.py, or point EVH_DISCOVERY_ROOT at an existing "
                f"one (config/env.sh sets it; a src/ snapshot cannot find it on its own).")

    # ---- the task's public face ---------------------------------------------------------------
    @property
    def entry(self) -> str:
        return self._impl.entry

    @property
    def seed_program(self) -> str:
        return self._impl.seed_program

    @property
    def description(self) -> str:
        t = self._impl
        rules = getattr(t, "rules", "") or COMMON_RULES
        contract = (getattr(t, "contract", "")
                    or f"The evaluator imports your program and calls `{t.entry}()`.")
        return f"{t.objective}\n\n{t.background}\n\n{rules}\n\n{contract} `combined_score` is higher-is-better."

    # ---- verifier ------------------------------------------------------------------------------
    def evaluate(self, code: str, test: bool = False) -> EvalResult:
        """Score one candidate program. ``test`` scores the held-out split of a task that has one, which only the
        figure's rescoring pass does: the search never sees it."""
        key = hashlib.sha1(code.encode()).hexdigest() + ("|test" if test else "")
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        banned = sorted(set(FORBIDDEN.findall(code)))
        if isinstance(self._impl, ExternalTask):
            res = self._execute_external(code, test)
        elif banned:
            res = EvalResult(0.0, False, {"valid": False}, None, f"forbidden import/use: {banned}")
        else:
            arrays, err, cpu_s, tail = self._execute(code)
            if arrays is None:
                res = EvalResult(0.0, False, {"valid": False}, None, err, cpu_s, tail)
            else:
                try:
                    score, diag, payload = self._impl.score(arrays)
                    res = EvalResult(float(score), bool(diag.get("valid", score > 0)), diag, payload,
                                     None, cpu_s, tail)
                except Exception as exc:  # a malformed design must score 0, not crash the rollout
                    res = EvalResult(0.0, False, {"valid": False}, None,
                                     f"evaluation error: {type(exc).__name__}: {exc}"[:300], cpu_s, tail)
        with self._lock:
            self._cache[key] = res
        return res

    def _execute_external(self, code: str, test: bool) -> EvalResult:
        """Hand the candidate to the benchmark's own scorer, which runs in the discovery interpreter.

        The runner reports one JSON record. Anything else - a crash, a timeout, no record - is an invalid candidate
        scoring 0, never an exception: a rollout must not die because one program was bad.
        """
        impl = self._impl
        with tempfile.TemporaryDirectory() as tmp:
            cand = os.path.join(tmp, "candidate.py")
            out = os.path.join(tmp, "result.json")
            Path(cand).write_text(code)
            env = {**CHILD_ENV, "EVH_DISCOVERY_ROOT": DISCOVERY_ROOT, "MPLCONFIGDIR": tmp, "HOME": tmp}
            cpu0 = resource.getrusage(resource.RUSAGE_CHILDREN)
            try:
                proc = subprocess.run(impl.command(cand, out, test), cwd=tmp, env=env,
                                      capture_output=True, text=True, timeout=impl.timeout)
            except subprocess.TimeoutExpired:
                return EvalResult(0.0, False, {"valid": False}, None,
                                  f"the evaluator did not finish within {impl.timeout:.0f}s")
            cpu1 = resource.getrusage(resource.RUSAGE_CHILDREN)
            dt = (cpu1.ru_utime + cpu1.ru_stime) - (cpu0.ru_utime + cpu0.ru_stime)
            tail = (proc.stdout[-600:] + proc.stderr[-1200:]).strip()
            if not os.path.exists(out):
                return EvalResult(0.0, False, {"valid": False}, None,
                                  f"the evaluator wrote no result (exit {proc.returncode})", dt, tail)
            rec = json.loads(Path(out).read_text())
            return EvalResult(float(rec.get("score") or 0.0), bool(rec.get("valid")),
                              rec.get("diagnostics") or {}, rec.get("payload"),
                              rec.get("diagnostics", {}).get("error"), dt, tail[-400:])

    def _execute(self, code: str):
        cpu_limit = self.cpu_limit
        # The CPU limit is set INSIDE the child, after exec: preexec_fn is not safe with threads (the forked child can
        # deadlock before exec), and a deadlocked child would be scored as an invalid program.
        launcher = ("import resource, runpy, sys; "
                    f"resource.setrlimit(resource.RLIMIT_CPU, ({cpu_limit}, {cpu_limit + 5})); "
                    "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")

        with tempfile.TemporaryDirectory() as tmp:
            cand = os.path.join(tmp, "candidate.py")
            npz = os.path.join(tmp, "out.npz")
            Path(cand).write_text(code)
            cpu0 = resource.getrusage(resource.RUSAGE_CHILDREN)
            try:
                proc = subprocess.run([sys.executable, "-I", "-c", launcher, str(CHILD),
                                       self.entry, cand, npz],
                                      cwd=tmp, env=CHILD_ENV, capture_output=True, text=True,
                                      timeout=self.wall_timeout)
            except subprocess.TimeoutExpired:
                print(f"    WARNING wall-clock timeout ({self.wall_timeout:.0f}s) evaluating a {self.name} "
                      f"program - check for CPU contention before trusting this score", flush=True)
                return None, f"wall-clock timeout after {self.wall_timeout:.0f}s", self.wall_timeout, ""
            cpu1 = resource.getrusage(resource.RUSAGE_CHILDREN)
            dt = (cpu1.ru_utime + cpu1.ru_stime) - (cpu0.ru_utime + cpu0.ru_stime)
            tail = (proc.stdout[-800:] + proc.stderr[-1500:]).strip()
            if proc.returncode in (-signal.SIGXCPU, -signal.SIGKILL):
                return None, f"killed: exceeded the CPU-time limit ({cpu_limit} s)", dt, tail[-400:]
            if proc.returncode != 0 or not os.path.exists(npz):
                return None, f"program failed (exit {proc.returncode})", dt, tail
            with np.load(npz) as z:
                arrays = [z[k] for k in sorted(z.files, key=lambda k: int(k.split("_")[-1]))]
            return arrays, None, dt, tail[-400:]

    # ---- default view --------------------------------------------------------------------------
    def render(self, payload: dict) -> bytes:
        """PNG bytes of the task's own renderer for an evaluated state."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "view.png")
            self._impl.render(payload, path)
            return Path(path).read_bytes()

    @staticmethod
    def state_of(payload: dict | None) -> dict:
        """The evaluated state as plain JSON, for tools to compute on or draw from."""
        return _jsonable(payload or {})
