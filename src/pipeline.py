"""The EvoVisualHarness loop for one task family, driven by a configuration file.

    python3 src/pipeline.py config/pipelines/babyvision.yaml                 # one evolve run
    python3 src/pipeline.py config/pipelines/babyvision.yaml --name run2     # a second, independent run
    python3 src/pipeline.py config/pipelines/babyvision.yaml --dry-run       # print the resolved configuration

The configuration is ``config/pipeline.yaml`` (defaults) overlaid with the given file and the command-line overrides.
A run checks itself first (preflight: the seed harness, the runtime audit, one call to each model), then repeats
propose -> validate -> roll out -> gate (paired sign test against the incumbent, evidence twin for candidates that show
images) -> accept, for ``rounds`` rounds. It writes ``<run_root>/<campaign>/<name>/`` - every candidate package with its
rollouts and evidence, ``state.json`` (a killed run resumes from it) - and adds accepted harnesses to the visual harness
library ``<run_root>/<campaign>/library/`` (``library`` overrides it), which later families read first.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO = Path(os.environ.get("EVH_ROOT") or Path(__file__).resolve().parents[1])     # the checkout (also from a snapshot)
# EVH_SRC: a snapshot of src/ that scripts/pipeline/job.sh takes when a job starts, so that editing the tree while a run
# goes cannot reach it (spawned rollout processes re-import the source)
SRC = Path(os.environ.get("EVH_SRC") or REPO / "src")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@dataclass
class Config:
    """One evolve run. Field names are the keys of ``config/pipeline.yaml``."""
    task: str = ""                              # babyvision | framestream | glyphstream | custom:<dir> | cp26 | photonics2d ...
    campaign: str = "evh"
    name: Optional[str] = None                  # default: the task's name
    run_root: str = "runs"                      # relative paths are relative to the repository
    seed_harness: Optional[str] = None          # default: src/inner/harness (QA) or src/inner/harness_discovery
    library: Optional[str] = None               # default: <run_root>/<campaign>/library
    rounds: int = 3
    proposals: int = 4                          # candidates per round (K)
    alpha: float = 0.125                        # level of the paired sign test against the incumbent
    parallel: int = 12                          # rollouts in flight
    # question-answering families
    gate_split: str = "gate"                    # the questions acceptance is decided on
    gate_passes: int = 1
    feedback_split: Optional[str] = "feedback"  # the questions the proposer studies one by one (None: the gate split)
    feedback_passes: int = 1
    gate_unit: str = "question"                 # sign-test unit: question (passes aggregated) or rollout
    twin_mode: str = "swap"                     # evidence twin: swap (another question's image) or black
    examples_per_type: int = 1                  # example images per question type in the proposer's prompt
    # discovery families
    k: int = 6                                  # paired seeds per candidate
    evals: int = 20                             # evaluator calls per rollout
    # search
    dimensions: bool = True                     # each round starts with the proposer's own brainstorm of dimensions
    mmr: Optional[float] = 0.7                  # pick dimensions by maximal marginal relevance with this novelty weight
    exploit: int = 2                            # with mmr: slots for the proposer's top-ranked dimensions
    other_parents: int = 2                      # with mmr: slots for dimensions built on an archived parent
    crossover: bool = True                      # combine the round's two best candidates into one more
    novelty: bool = True                        # novelty judge + code audit (hard-coded conclusions are refused)
    targeted: bool = True                       # judge a part on the questions where it acted
    archive_from: List[str] = field(default_factory=list)   # earlier run directories whose candidates join the archive
    incumbent_rollouts: Optional[str] = None    # a run_harness result for the seed harness, reused as round 0
    preflight: bool = True

    @classmethod
    def load(cls, path: Optional[str], overrides: Optional[Dict[str, Any]] = None) -> "Config":
        data: Dict[str, Any] = {}
        base = REPO / "config" / "pipeline.yaml"
        if base.is_file():
            data.update(yaml.safe_load(base.read_text()) or {})
        if path:
            data.update(yaml.safe_load(Path(path).read_text()) or {})
        data.update({k: v for k, v in (overrides or {}).items() if v is not None})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise SystemExit(f"unknown configuration keys: {unknown}")
        cfg = cls(**data)
        if not cfg.task:
            raise SystemExit("the configuration names no task")
        return cfg

    # ---- derived paths -------------------------------------------------------------------------------------------
    def _abs(self, p: str) -> Path:
        p = Path(os.path.expandvars(os.path.expanduser(p)))
        return p if p.is_absolute() else REPO / p

    @property
    def run_dir(self) -> Path:
        name = self.name or self.task.rsplit("/", 1)[-1].replace(":", "_")
        return self._abs(self.run_root) / self.campaign / name

    @property
    def library_dir(self) -> Path:
        return self._abs(self.library) if self.library else self._abs(self.run_root) / self.campaign / "library"

    @property
    def seed_dir(self) -> Path:
        if self.seed_harness:
            return self._abs(self.seed_harness)
        from inner.tasks.registry import is_qa
        return REPO / "src" / "inner" / ("harness" if is_qa(self.task) else "harness_discovery")


def preflight(cfg: Config) -> str:
    """Before hours of rollouts. Returns a problem description, or "".

    1. the seed harness: its spec.json (what the proposer builds on) matches its files (what runs), it carries no known
       hard-coded conclusion, and with the code audit on it passes the audit - a seed the audit refuses makes every
       child built on it refused too;
    2. the runtime audit (QA families): every kind of harness part reaches the model as designed;
    3. one tiny call to each model with the configured key."""
    from outer.proposing.propose import spec_drift
    from outer.rounds.evolve import HARDCODED_MARKERS
    seed = cfg.seed_dir
    drift = spec_drift(seed)
    if drift:
        return f"the seed harness {seed}: spec.json does not match its files: " + "; ".join(drift)[:600]
    text = "".join(p.read_text(errors="ignore") for p in seed.rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".md"))
    hits = [m for m in HARDCODED_MARKERS if m in text]
    if hits:
        return f"the seed harness {seed} carries known hard-coded conclusions: {hits}"
    print(f"preflight: seed harness {seed.name}: spec.json matches its files, no known hard-coded conclusion", flush=True)
    from inner.tasks.registry import is_qa
    if is_qa(cfg.task):
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "tests" / "runtime_audit.py")], capture_output=True,
                           text=True, timeout=900)
        if r.returncode != 0:
            fails = [line for line in r.stdout.splitlines() if line.startswith("FAIL")]
            return "runtime audit failed: " + "; ".join(fails[:5])[:600]
        print("preflight: runtime audit " + (r.stdout.strip().splitlines() or ["ok"])[-1], flush=True)
    from inner.runtime.llm import EXECUTOR, PROPOSER, LLMError, chat
    for model in sorted({EXECUTOR, PROPOSER}):
        try:
            chat(model, [{"role": "user", "content": "Reply with the single word: ok"}], max_tokens=16, retries=1,
                 timeout=120.0, label="preflight")
        except LLMError as exc:
            return f"{model or '(no model)'} is not usable: {str(exc)[:300]}"
    print(f"preflight: API reachable for {sorted({EXECUTOR, PROPOSER})}", flush=True)
    if cfg.novelty and (seed / "spec.json").exists():
        from outer.genome.harness_spec import HarnessSpec, to_proposer_format
        from outer.rounds.evolve import _cid, novelty_judge
        spec = HarnessSpec.from_json(to_proposer_format(json.loads((seed / "spec.json").read_text())), family="qa")
        j = novelty_judge([(spec, seed)], {}, None, lambda m: print(m, flush=True)).get(_cid(seed), {})
        if j.get("hardcoded"):
            return f"the seed harness fails the code audit (every child would too): {str(j.get('hardcoded_reason'))[:400]}"
        print("preflight: seed harness passes the code audit" + ("" if j else " (the judge returned nothing)"), flush=True)
    return ""


def apply_settings(cfg: Config) -> None:
    """The gate's unit and the twin's mode: through the environment for the spawned rollout processes, and on the
    already-imported modules for this one (they read the environment at import time)."""
    os.environ["EVH_GATE_UNIT"] = cfg.gate_unit
    os.environ["EVH_TWIN_MODE"] = cfg.twin_mode
    import inner.runtime.qa as qa
    import outer.reward.evidence as evidence
    qa.TWIN_MODE, evidence.GATE_UNIT = cfg.twin_mode, cfg.gate_unit


def run(cfg: Config, log=None) -> dict:
    """Run (or resume) the loop and return its final state (``state.json``)."""
    apply_settings(cfg)
    from outer.rounds.evolve import evolve
    log = log or (lambda m: print(m, flush=True))
    return evolve(cfg.task, out=cfg.run_dir, seed_pkg=cfg.seed_dir, rounds=cfg.rounds, proposals=cfg.proposals,
                  k=cfg.k, evals=cfg.evals, parallel=cfg.parallel, alpha=cfg.alpha, library_root=cfg.library_dir,
                  incumbent_rollouts=cfg.incumbent_rollouts, qa_split=cfg.gate_split, qa_passes=cfg.gate_passes,
                  dimensions_mode=cfg.dimensions, archive_from=[cfg._abs(p) for p in cfg.archive_from], mmr=cfg.mmr,
                  crossover=cfg.crossover, exploit=cfg.exploit, examples_per_type=cfg.examples_per_type,
                  other_parents=cfg.other_parents, feedback_split=cfg.feedback_split,
                  feedback_passes=cfg.feedback_passes, novelty=cfg.novelty, targeted=cfg.targeted, log=log)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="a YAML file over config/pipeline.yaml")
    ap.add_argument("--task")
    ap.add_argument("--name")
    ap.add_argument("--campaign")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--proposals", type=int)
    ap.add_argument("--parallel", type=int)
    ap.add_argument("--run-root")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved configuration and stop")
    a = ap.parse_args(argv)
    cfg = Config.load(a.config, {"task": a.task, "name": a.name, "campaign": a.campaign, "rounds": a.rounds,
                                 "proposals": a.proposals, "parallel": a.parallel, "run_root": a.run_root})
    if a.dry_run:
        print(json.dumps({**dataclasses.asdict(cfg), "run_dir": str(cfg.run_dir), "library_dir": str(cfg.library_dir),
                          "seed_dir": str(cfg.seed_dir)}, indent=1))
        return 0
    apply_settings(cfg)
    from inner.runtime.pool import widen_affinity
    print(f"cores available to this job: {widen_affinity()}", flush=True)
    if cfg.preflight and not a.skip_preflight:
        problem = preflight(cfg)
        if problem:
            print(f"PREFLIGHT FAILED - not starting: {problem}", flush=True)
            return 4
    from outer.rounds.evolve import SystemicFailure
    try:
        state = run(cfg)
    except SystemicFailure as exc:
        print(f"\nSTOPPED - systemic failure, the round was not recorded; rerun to resume: {exc}", flush=True)
        return 3
    print("\nFINAL incumbent:", state["incumbent"], "mean", state["incumbent_mean"])
    print("accepted:", json.dumps([(x["round"], x["name"], x["mean"]) for x in state["accepted"]]))
    print("library:", cfg.library_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
