"""Score a discovery run's evolved programs on the split the search never saw.

The in-loop score of a task with a held-out split is deliberately not the reported one (inner/evaluation/runners/
u_shape.py explains why), so the figure's numbers come from here: take the best program of every rollout, run the
task's reported mode over it, and report the per-rollout scores with their mean.

    python3 scripts/discovery/rescore.py <run-dir> [--package incumbent|<name>] [--reps 1]

``--reps`` repeats each program, which matters when a program is itself stochastic: SimpleTES's released u_shape
program seeds differential_evolution from an unseeded RNG and lands in three different basins, so a single draw is
not its score.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from inner.tasks.discovery import DiscoveryTask  # noqa: E402


def programs(run: Path, package: str) -> list[str]:
    """The best program of every rollout, from state.json for the final incumbent or a candidate's evaluation.json."""
    if package == "incumbent":
        rollouts = json.loads((run / "state.json").read_text())["incumbent_rollouts"]
    else:
        rollouts = json.loads((run / package / "evaluation.json").read_text())["rollouts"]
    return [r["best_program"] for r in rollouts if not r.get("blank_visual") and r.get("best_program")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--package", default="incumbent")
    ap.add_argument("--reps", type=int, default=1)
    a = ap.parse_args()

    state = json.loads((a.run / "state.json").read_text())
    task = DiscoveryTask(state["task"])
    progs = programs(a.run, a.package)
    rows = []
    for i, code in enumerate(progs):
        # the trailing newlines differ per repetition only to miss evaluate()'s sha1 cache; they change no behaviour
        scores = [task.evaluate(code + "\n" * rep, test=True).score for rep in range(a.reps)]
        rows.append({"rollout": i, "scores": [round(s, 6) for s in scores], "mean": statistics.mean(scores)})
        print(f"  rollout {i}: {[round(s, 4) for s in scores]}", flush=True)
    means = [r["mean"] for r in rows]
    out = {"run": str(a.run), "task": state["task"], "package": a.package, "reps": a.reps,
           "in_loop_mean": state.get("incumbent_mean"), "rollouts": rows,
           "mean": statistics.mean(means), "median": statistics.median(means),
           "min": min(means), "max": max(means)}
    print(json.dumps({k: v for k, v in out.items() if k != "rollouts"}, indent=1))
    (a.run / f"rescore_{a.package}.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
