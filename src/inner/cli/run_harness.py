"""Run one harness package on one task family, rollouts in parallel processes; write every rollout to JSON.

This is the measurement behind every comparison (seed, baseline and evolved harnesses, each with its evidence twin).
Rollouts that failed on transport are kept but marked ``crashed``: they are excluded from scores, never counted as zero.

    python -m inner.cli.run_harness --harness src/inner/harness --task babyvision --split paper_heldout --passes 3 --tag seed_bv
    python -m inner.cli.run_harness --harness <evolved> --task babyvision --split paper_heldout --passes 3 --blank-visual --tag twin
    python -m inner.cli.run_harness --harness src/inner/harness_discovery --task cp26 -n 16 --tag seed_cp26

Question-answering families (babyvision, framestream, glyphstream, custom:<dir>) run one rollout per question and pass
of ``--split``; discovery families run ``-n`` rollouts with seeds ``--seed0 ..``. ``--blank-visual`` runs the evidence
twin: with EVH_TWIN_MODE=swap the harness's own views come from another question, with black, they are blanked.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path
from typing import Optional

REPO = Path(os.environ.get("EVH_ROOT") or Path(__file__).resolve().parents[3])     # the checkout (also from a snapshot)


def run(harness: str | Path, task: str, *, split: Optional[str] = None, passes: int = 1, limit: Optional[int] = None,
        rollouts: int = 8, seed0: int = 0, evals: int = 20, parallel: int = 8, blank_visual: bool = False,
        out: Optional[Path] = None) -> dict:
    """Run the rollouts and return the summary (written to ``out`` as JSON when given)."""
    from inner.runtime.llm import EXECUTOR, effort_for
    from inner.runtime.pool import run_rollouts
    from inner.runtime.runner import load_harness
    from inner.tasks.registry import is_qa, module
    pkg = Path(harness).resolve()
    h = load_harness(pkg)
    if is_qa(task):
        seeds = module(task).seeds_for(split or "all", passes)[: limit or None]
    else:
        seeds = list(range(seed0, seed0 + rollouts))
    t0 = time.time()
    print(f"{h.name} on {task}: {len(seeds)} rollouts, blank_visual={blank_visual}", flush=True)
    records = run_rollouts([(str(pkg), task, s, evals, blank_visual) for s in seeds], parallel)
    ok = [r for r in records if not r["crashed"]]
    scores = [r["best_score"] for r in ok]
    summary = {"harness": h.name, "harness_path": str(pkg), "task": task, "split": split,
               "passes": passes if is_qa(task) else None, "executor": EXECUTOR, "effort": effort_for(EXECUTOR),
               "blank_visual": blank_visual, "evals": evals, "n": len(records), "n_ok": len(ok),
               "mean": st.mean(scores) if scores else None, "std": st.pstdev(scores) if len(scores) > 1 else 0.0,
               "best": max(scores) if scores else None,
               "visual_calls_per_rollout": st.mean(r["visual_calls"] for r in ok) if ok else None,
               "images_per_rollout": st.mean(r["images_shown"] for r in ok) if ok else None,
               "wall_s": round(time.time() - t0, 1), "rollouts": records}
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=1))
    print(f"\n{h.name} {task}: mean {summary['mean']} std {summary['std']:.4f} best {summary['best']} "
          f"({len(ok)}/{len(records)} ok)" + (f"  -> {out}" if out else ""), flush=True)
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    from inner.runtime.pool import widen_affinity
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", default=str(Path(__file__).resolve().parents[1] / "harness"),
                    help="a package dir with agent.yaml (default: the initial harness)")
    ap.add_argument("--task", required=True, help="babyvision | framestream | glyphstream | custom:<dir> | cp26 | ...")
    ap.add_argument("--split", default=None, help="QA families: which questions (default: all)")
    ap.add_argument("--passes", type=int, default=1, help="QA families: passes over the split")
    ap.add_argument("--limit", type=int, default=None, help="QA families: only the first N rollouts (smoke tests)")
    ap.add_argument("-n", "--rollouts", type=int, default=8, help="discovery families: rollouts")
    ap.add_argument("--seed0", type=int, default=0, help="discovery families: rollout seeds are seed0..seed0+n-1")
    ap.add_argument("--evals", type=int, default=20, help="discovery families: evaluator calls per rollout")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--blank-visual", action="store_true", help="run the evidence twin")
    ap.add_argument("--tag", required=True, help="the result file name (refuses to overwrite)")
    ap.add_argument("--out", default=str(Path(os.environ.get("RUN_ROOT") or REPO / "runs") / "measurements"))
    a = ap.parse_args(argv)
    out = Path(a.out) / f"{a.tag}.json"
    if out.exists():
        print(f"refusing to overwrite {out}; pick another --tag", file=sys.stderr)
        return 5
    print(f"cores available to this job: {widen_affinity()}", flush=True)
    run(a.harness, a.task, split=a.split, passes=a.passes, limit=a.limit, rollouts=a.rollouts, seed0=a.seed0,
        evals=a.evals, parallel=a.parallel, blank_visual=a.blank_visual, out=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
