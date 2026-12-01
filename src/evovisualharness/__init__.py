"""EvoVisualHarness: evolve a task-specific visual harness around a frozen multimodal model.

Thin Python entry points over the loop (``src/pipeline.py``) and the executor runtime (``inner``).

    import evovisualharness as evh
    task = evh.Task.from_examples("my-task", "what the task is", train_batch)    # or evh.examples.babyvision.init_task()
    result = evh.optimize(task, rounds=3, proposals_per_round=4)
    result.best_harness_path, result.library_path
"""
from .api import (  # noqa: F401
    DEFAULT_ROUNDS,
    INITIAL_DISCOVERY_HARNESS,
    INITIAL_HARNESS,
    ROOT,
    Result,
    Task,
    load_task,
    optimize,
    run_harness,
)
from . import examples  # noqa: F401

__version__ = "0.1.0"
__all__ = ["DEFAULT_ROUNDS", "INITIAL_DISCOVERY_HARNESS", "INITIAL_HARNESS", "ROOT", "Result", "Task", "load_task",
           "optimize", "run_harness", "examples", "__version__"]
