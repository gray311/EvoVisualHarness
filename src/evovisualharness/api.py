"""Single-call entry points over the EvoVisualHarness loop.

``optimize``     evolves a visual harness for one task family - a task description plus a train batch of examples, or a
                 built-in family - and returns the evolved harness package and the visual harness library. It builds a
                 ``pipeline.Config`` from keyword arguments and runs ``pipeline.run`` - exactly what
                 ``python3 src/pipeline.py <config.yaml>`` does - then reads the run directory back into a ``Result``.
``run_harness``  runs one harness package (the initial harness, a baseline or an evolved package) on a split of a task
                 family and returns the summary of its rollouts; ``blank_visual=True`` runs its evidence twin.
``load_task``    a built-in family (``babyvision``, ``framestream``, ``glyphstream``, the discovery tasks) or a
                 ``custom:<dir>`` family written by ``Task.from_examples``.

Models and the endpoint come from the environment (``config/local.env``; ``executor_lm=`` / ``proposer_lm=`` override).
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

ROOT = Path(os.environ.get("EVH_ROOT") or Path(__file__).resolve().parents[2])   # the checkout (config/, runs/)
SRC = Path(__file__).resolve().parents[1]              # the source in use (the tree, or a job's snapshot of it)
if str(SRC) not in sys.path:                           # inner/, outer/ and pipeline.py live under src/
    sys.path.insert(0, str(SRC))

INITIAL_HARNESS = SRC / "inner" / "harness"                    # question answering: a system prompt, no tools
INITIAL_DISCOVERY_HARNESS = SRC / "inner" / "harness_discovery"  # discovery: edit / evaluate / finish + one skill
DEFAULT_ROUNDS = 3


def _refuse_in_worker(what: str) -> None:
    """Rollouts run in spawned processes, and a spawned process imports the main script again: a call at the top level of
    a script would start the loop once more in every worker. Say so instead of letting the pool break."""
    import multiprocessing as mp
    if mp.parent_process() is not None:
        raise RuntimeError(f"evovisualharness.{what}() was called while a rollout process imported your script. Rollouts run "
                           "in spawned processes, which import the main module: put the call under "
                           "`if __name__ == \"__main__\":`")


def _set_models(executor_lm: Optional[str], proposer_lm: Optional[str]) -> None:
    """Point this process and the rollout processes it spawns at the given models: the environment for the children,
    and every already-imported module that keeps its own copy of the names."""
    for var, value in (("EVH_EXECUTOR", executor_lm), ("EVH_PROPOSER", proposer_lm)):
        if value:
            os.environ[var] = value
    for mod in list(sys.modules.values()):
        if getattr(mod, "__name__", "").startswith(("inner.", "outer.")):
            if executor_lm and hasattr(mod, "EXECUTOR"):
                mod.EXECUTOR = executor_lm
            if proposer_lm and hasattr(mod, "PROPOSER"):
                mod.PROPOSER = proposer_lm


# ----------------------------------------------------------------------------------------------------------------------
# tasks
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Task:
    """A task family as the loop sees it: its registry name, the questions the gate decides on and the questions the
    proposer studies, and (for built-in families) the held-out split to report."""
    name: str                                   # registry name: babyvision | framestream | ... | custom:<dir> | cp26 ...
    description: str = ""
    gate_split: str = "gate"
    feedback_split: Optional[str] = "feedback"  # None: the proposer studies the gate questions themselves
    test_split: Optional[str] = "test"
    gate_passes: int = 1
    family: str = "qa"                          # qa | discovery

    @property
    def title(self) -> str:
        if self.name.startswith("custom:"):
            from inner.tasks.registry import module
            return module(self.name).title
        return self.name

    @classmethod
    def from_examples(cls, name: str, description: str, train_batch: Iterable[dict], *,
                      test_batch: Iterable[dict] = (), answer: str = "exact", judge_instructions: str = "",
                      memory_images: Optional[int] = None, memory_pixels: Optional[int] = None,
                      root: Union[str, Path, None] = None) -> "Task":
        """A task family from a task description and a train batch.

        Each example is ``{"question": str, "answer": str, "image": path | PIL.Image}`` - or ``"frames": [...]`` for a
        frame stream (the frames reach the harness one at a time, the executor sees only the last one) - with an
        optional ``"type"`` (splits are stratified by it). The train batch is split into the questions the proposer
        studies (feedback) and the questions acceptance is decided on (gate); ``test_batch`` is kept out of the loop
        for your own held-out measurement. ``answer``: "exact" (normalised exact match) or "judge" (the judge model,
        EVH_JUDGE, decides; an exact match is always right). The family is written to ``root`` (default
        ``runs/tasks/<name>``) so that every rollout process can read it."""
        _refuse_in_worker("Task.from_examples")
        from inner.tasks.custom import write_family
        examples = [dict(e) for e in train_batch] + [dict(e, split="test") for e in test_batch]
        root = Path(root) if root else ROOT / "runs" / "tasks" / name
        reg = write_family(root, name=name, description=description, examples=examples, answer=answer,
                           judge_instructions=judge_instructions, memory_images=memory_images,
                           memory_pixels=memory_pixels)
        return cls(name=reg, description=description)


_BUILTIN = {
    # the paper's protocol: the loop sees VISTA's 14 selection questions (2 passes), reports the 25 held-out ones
    "babyvision": dict(gate_split="paper_selection", feedback_split=None, test_split="paper_heldout", gate_passes=2,
                       description="BabyVision visual tracking (Maze, Connect the lines): one image, one question."),
    "framestream": dict(gate_split="fs_gate", feedback_split="fs_feedback", test_split="fs_test",
                        description="8-frame scenes streamed to the harness; the executor sees only the last frame."),
    "glyphstream": dict(gate_split="gs_gate", feedback_split="gs_feedback", test_split="gs_test",
                        description="FrameStream's questions about letters code cannot tell apart; memory capped by pixels."),
}


def load_task(name: str) -> Task:
    """A built-in family (``babyvision``, ``framestream``, ``glyphstream``), a discovery task (``cp26``,
    ``heilbronn11``, ``photonics2d``, ``thermoelastic2d``, ``beams2d``) or a ``custom:<dir>`` family."""
    if name in _BUILTIN:
        return Task(name=name, **_BUILTIN[name])
    if name.startswith("custom:"):
        from inner.tasks.registry import module
        return Task(name=name, description=module(name).description)
    from inner.tasks.discovery import SUPPORTED
    if name in SUPPORTED:
        return Task(name=name, family="discovery", gate_split="", feedback_split=None, test_split=None,
                    description=f"discovery task {name}: one seed program, a verifier and a renderer")
    raise ValueError(f"unknown task {name!r}; built-in: {sorted(_BUILTIN)} + {list(SUPPORTED)}, or custom:<dir>")


# ----------------------------------------------------------------------------------------------------------------------
# optimize = the evolve loop
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Result:
    """What the loop left in its run directory."""
    run_dir: Path
    task: str
    rounds_completed: int
    best_harness_path: Optional[Path]           # the evolved visual harness: agent.yaml, system.md, tools/, custom_tools/,
                                                # middlewares/, skills/, subagents/, spec.json
    best_score: Optional[float]                 # its in-loop mean on the gate questions (selection, not held-out)
    accepted: List[dict] = field(default_factory=list)     # per accepted round: name, mean, evidence
    library_path: Optional[Path] = None         # the visual harness library (index.json + accepted packages)
    state_path: Optional[Path] = None

    def library(self) -> Dict[str, Any]:
        """The library's index: {"harnesses": [...], "operations": [...]} with the evidence that admitted each."""
        if self.library_path is None or not (self.library_path / "index.json").is_file():
            return {"harnesses": [], "operations": []}
        return json.loads((self.library_path / "index.json").read_text())


def _result(cfg, task: str) -> Result:
    state_path = cfg.run_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    return Result(run_dir=cfg.run_dir, task=task, rounds_completed=int(state.get("round", 0)),
                  best_harness_path=Path(state["incumbent"]) if state.get("incumbent") else None,
                  best_score=state.get("incumbent_mean"), accepted=list(state.get("accepted", [])),
                  library_path=cfg.library_dir, state_path=state_path if state_path.is_file() else None)


def optimize(task: Union[Task, str], *, train_batch: Optional[Iterable[dict]] = None, description: str = "",
             seed_harness: Union[str, Path, None] = None, executor_lm: Optional[str] = None,
             proposer_lm: Optional[str] = None, rounds: int = DEFAULT_ROUNDS, proposals_per_round: int = 4,
             campaign: str = "evh", name: Optional[str] = None, run_root: Union[str, Path, None] = None,
             library: Union[str, Path, None] = None, preflight: bool = True, dry_run: bool = False,
             **pipeline_overrides: Any) -> Result:
    """Evolve a visual harness for ``task`` and return it with the visual harness library.

    task                 a ``Task`` (``Task.from_examples(...)``, ``load_task(...)``), a built-in family name, or - with
                         ``train_batch`` and ``description`` - the name of a new family to build from examples
    seed_harness         the harness the loop starts from (default: ``INITIAL_HARNESS``, a prompt and no tools; for
                         discovery tasks ``INITIAL_DISCOVERY_HARNESS``)
    executor_lm          the frozen executor (default ``EVH_EXECUTOR``); proposer_lm: the proposer (``EVH_PROPOSER``)
    rounds, proposals_per_round, campaign, name, run_root, library: as in ``config/pipeline.yaml``
    pipeline_overrides   any other ``pipeline.Config`` field (``alpha``, ``parallel``, ``twin_mode``, ``novelty`` ...)
    preflight            check the seed harness, the runtime and the endpoint first (a failure raises RuntimeError)
    dry_run              resolve the configuration and return without running anything

    The run directory is ``<run_root>/<campaign>/<name>/`` and the library ``<run_root>/<campaign>/library/``: a killed
    call resumes where it stopped when called again with the same arguments.
    """
    _refuse_in_worker("optimize")
    if isinstance(task, str) and train_batch is not None:
        task = Task.from_examples(task, description, train_batch,
                                  root=Path(run_root) / "tasks" / task if run_root is not None else None)
    t = task if isinstance(task, Task) else load_task(task)
    _set_models(executor_lm, proposer_lm)
    import pipeline as p
    data: Dict[str, Any] = dict(task=t.name, campaign=campaign, rounds=int(rounds), proposals=int(proposals_per_round),
                                name=name or t.title.replace("/", "_").replace(" ", "_"))
    if t.family == "qa":
        data.update(gate_split=t.gate_split, gate_passes=t.gate_passes, feedback_split=t.feedback_split)
    if seed_harness is not None:
        data["seed_harness"] = str(Path(seed_harness).resolve())
    if run_root is not None:
        data["run_root"] = str(Path(run_root).resolve())
    if library is not None:
        data["library"] = str(Path(library).resolve())
    data.update({k: v for k, v in pipeline_overrides.items() if v is not None})
    try:
        cfg = p.Config.load(None, data)
    except SystemExit as exc:
        raise RuntimeError(str(exc)) from None
    if dry_run:
        return _result(cfg, t.name)
    p.apply_settings(cfg)
    if preflight:
        problem = p.preflight(cfg)
        if problem:
            raise RuntimeError(f"preflight failed: {problem}")
    p.run(cfg)
    return _result(cfg, t.name)


# ----------------------------------------------------------------------------------------------------------------------
# run_harness = one harness package on a split of a task family
# ----------------------------------------------------------------------------------------------------------------------
def run_harness(harness_dir: Union[str, Path, None], task: Union[Task, str], *, split: Optional[str] = None,
                passes: int = 1, blank_visual: bool = False, rollouts: int = 8, evals: int = 20, parallel: int = 8,
                out: Union[str, Path, None] = None, executor_lm: Optional[str] = None) -> Dict[str, Any]:
    """Run ``harness_dir`` (a package with agent.yaml; ``None`` = the initial harness) on ``task`` and return the summary
    (mean score, per-rollout records). QA families: one rollout per question and pass of ``split`` (default: the task's
    held-out split); discovery families: ``rollouts`` rollouts. ``blank_visual=True`` runs the evidence twin."""
    _refuse_in_worker("run_harness")
    t = task if isinstance(task, Task) else load_task(task)
    _set_models(executor_lm, None)
    from inner.cli.run_harness import run
    pkg = Path(harness_dir) if harness_dir else (INITIAL_HARNESS if t.family == "qa" else INITIAL_DISCOVERY_HARNESS)
    return run(pkg, t.name, split=split or t.test_split, passes=passes, rollouts=rollouts, evals=evals,
               parallel=parallel, blank_visual=blank_visual, out=Path(out) if out else None)
