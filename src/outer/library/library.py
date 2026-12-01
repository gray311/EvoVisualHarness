"""The visual harness library: accepted harnesses, kept for later task families to start from.

Layout (one directory, shared by every family of a campaign):

    index.json              {"harnesses": [...], "operations": [...]}
    <family>/<package>/     every accepted harness package, whole (agent.yaml, system.md, tools/, custom_tools/,
                            middlewares/, skills/, subagents/, spec.json)

Stored at two granularities from the same data: whole harnesses carry the skill text that makes their tools get used;
single operations (generated tools with their code) transfer more widely. The proposer of a new family is shown both,
other families first. Entries record the evidence that admitted them - the paired comparison with the incumbent and the
comparison with the evidence twin - so a later family sees not only what worked but whether the agent relied on it.
Operations that were never called are trimmed rather than accumulated.
"""
from __future__ import annotations

import fcntl
import json
import shutil
import time
from contextlib import contextmanager
from pathlib import Path


def _label(task: str) -> tuple[str, str]:
    """(label, family) for a task name: a custom family is filed under its own name, not its directory."""
    from inner.tasks.registry import CUSTOM_PREFIX, is_qa, module
    label = module(task).title if str(task).startswith(CUSTOM_PREFIX) else str(task)
    return label, ("qa" if is_qa(task) else "discovery")


class Library:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.index = json.loads(self.index_path.read_text()) if self.index_path.exists() else {
            "harnesses": [], "operations": []}

    def save(self) -> None:
        self.index_path.write_text(json.dumps(self.index, indent=1))

    @contextmanager
    def _locked(self):
        """Two evolve jobs share one library. Reload under an exclusive lock before every write, so
        neither overwrites the other's entries with its stale in-memory copy."""
        with open(self.root / ".lock", "w") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                if self.index_path.exists():
                    self.index = json.loads(self.index_path.read_text())
                yield
                self.save()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def refresh(self) -> None:
        if self.index_path.exists():
            self.index = json.loads(self.index_path.read_text())

    def add(self, task: str, package: Path, spec: dict, evidence: dict, score_mean: float,
            tool_use: dict[str, int]) -> None:
        with self._locked():
            self._add(task, package, spec, evidence, score_mean, tool_use)

    def _add(self, task: str, package: Path, spec: dict, evidence: dict, score_mean: float,
             tool_use: dict[str, int]) -> None:
        task, family = _label(task)
        dest = self.root / task.replace("/", "_") / package.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(package, dest)
        self.index["harnesses"].append({
            "task": task, "family": family, "name": spec["name"], "path": str(dest),
            "rationale": spec.get("rationale", "")[:600], "score_mean": score_mean,
            "evidence": {k: evidence.get(k) for k in ("cell", "fixes", "breaks", "mean_gain", "relied_on",
                                                      "blank_drop")},
            "added": time.strftime("%Y-%m-%d %H:%M:%S")})
        for t in spec.get("custom_tools") or []:
            used = int(tool_use.get(t["name"], 0))
            if used == 0:
                continue   # trimmed: an operation nobody called is not evidence of anything
            self.index["operations"].append({
                "task": task, "harness": spec["name"], "name": t["name"],
                "description": t.get("description", "")[:400], "code": t.get("code", "")[:6000],
                "calls_in_acceptance_rollouts": used,
                "relied_on": evidence.get("relied_on")})

    def for_task(self, task: str, limit: int = 4) -> dict:
        """What a proposer working on `task` is shown: other tasks first - that is the transfer."""
        task = _label(task)[0]
        self.refresh()
        hs = sorted(self.index["harnesses"], key=lambda h: (h["task"] == task, -h["score_mean"]))[:limit]
        ops = sorted(self.index["operations"], key=lambda o: (o["task"] == task,
                                                              -o["calls_in_acceptance_rollouts"]))[:8]
        return {"harnesses": hs, "operations": ops}
