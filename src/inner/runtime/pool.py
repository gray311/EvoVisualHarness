"""Run rollouts in parallel PROCESSES, one fresh process per rollout.

The discovery tasks score a design with a physics solve and render it with matplotlib in the calling process; inside
threads, long solver calls contend for the GIL with every HTTP request and matplotlib (not thread-safe) draws from many
threads at once. A process per rollout has its own interpreter, GIL, matplotlib and solver state, and
``max_tasks_per_child=1`` gives every rollout a clean process, so nothing leaks from one rollout into the next.

Each worker arms faulthandler: a rollout that hangs dumps every thread's stack to the log.
"""
from __future__ import annotations

import faulthandler
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_HARNESS: dict[str, object] = {}


def widen_affinity() -> int:
    """Use every core the job owns. Returns how many that is.

    Slurm can pin each task to one cpu with an affinity mask while only rank 0 works; every rollout and evaluation
    subprocess would then share one core, and slow evaluations would be scored as invalid programs. The pin is a mask,
    not a cgroup limit, so widening it lets the kernel give the job exactly its cpuset. Children inherit it.
    """
    try:
        os.sched_setaffinity(0, range(os.cpu_count() or 1))
    except (OSError, AttributeError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _worker_init() -> None:
    faulthandler.enable(file=sys.stderr)
    faulthandler.dump_traceback_later(600, repeat=True, file=sys.stderr)


def rollout_job(job: tuple[str, str, int, int, bool]) -> dict:
    """job = (harness package path, task name, seed, eval budget, blank_visual) -> rollout record."""
    from inner.runtime.runner import load_harness, rollout_record, run

    pkg, task_name, seed, evals, blank = job
    try:
        harness = load_harness(pkg)
        from inner.tasks import registry
        if registry.is_qa(task_name):
            # one question per rollout; the seed label encodes question and pass
            from inner.runtime.qa import run_qa
            rec = run_qa(harness, registry.make(task_name, registry.module(task_name).task_id_of(seed)),
                         seed=seed, blank_visual=blank)
        else:
            from inner.tasks.discovery import DiscoveryTask
            rec = rollout_record(run(harness, DiscoveryTask(task_name), seed=seed, eval_budget=evals,
                                     blank_visual=blank))
    except Exception as exc:   # a failure to even start is a crashed rollout, never a zero score
        rec = {"harness": str(pkg), "task": task_name, "seed": seed, "blank_visual": blank,
               "crashed": True, "error": f"{type(exc).__name__}: {exc}"[:400], "best_score": 0.0,
               "seed_score": 0.0, "evals_used": 0, "turns": 0, "images_shown": 0, "calls": [],
               "history": [], "tool_counts": {}, "visual_calls": 0}
    rec["package"] = str(pkg)
    from inner.tasks import registry
    if registry.is_qa(task_name):
        print(f"  seed {seed}: best {rec['best_score']:.4f} (q{rec.get('task_id')} {rec.get('subtype')})  "
              f"turns {rec['turns']}  images {rec['images_shown']}  {Path(str(pkg)).name}{' BLANK' if blank else ''}"
              + (f"  CRASHED {str(rec.get('error'))[:80]}" if rec.get("crashed") else ""), flush=True)
        return rec
    print(f"  seed {seed}: best {rec['best_score']:.4f} (from {rec['seed_score']:.4f})  "
          f"evals {rec['evals_used']}  turns {rec['turns']}  images {rec['images_shown']}  "
          f"{Path(str(pkg)).name}{' BLANK' if blank else ''}"
          + (f"  CRASHED {str(rec.get('error'))[:80]}" if rec.get("crashed") else ""), flush=True)
    return rec


def run_rollouts(jobs: list[tuple[str, str, int, int, bool]], parallel: int) -> list[dict]:
    """Run every job; results come back in the order the jobs were given."""
    from concurrent.futures.process import BrokenProcessPool
    if not jobs:
        return []
    # one rollout per process: parallelism comes from processes, so each runs its numerical libraries single-threaded
    # (a BLAS pool per process - 64 threads on a 96-core host - oversubscribes the machine and can exhaust the
    # per-user thread limit); a value the caller set is kept
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    ctx = mp.get_context("spawn")
    try:
        with ProcessPoolExecutor(max_workers=max(1, min(parallel, len(jobs))), mp_context=ctx,
                                 initializer=_worker_init, max_tasks_per_child=1) as pool:
            return list(pool.map(rollout_job, jobs))
    except BrokenProcessPool as exc:
        raise RuntimeError("a rollout process died before returning (see its traceback above). The usual cause: the "
                           "script that called EvoVisualHarness runs it at import time - rollout processes are spawned "
                           "and import the main module, so guard the call with `if __name__ == \"__main__\":`") from exc
