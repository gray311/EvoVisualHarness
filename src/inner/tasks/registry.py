"""The question-answering task families the QA runtime (``inner/runtime/qa.py``) can run, by name.

Built-in families are modules with ``split()``, ``seeds_for()``, ``task_id_of()`` and a task class; a family built from
a task description and a batch of examples is named ``custom:<directory>`` (see ``inner.tasks.custom``), so that every
rollout process can rebuild it from disk. Everything that needs a family asks here.
"""
from __future__ import annotations

import importlib

QA_TASKS = {
    "babyvision": "inner.tasks.babyvision:BabyVisionTask",
    "framestream": "inner.tasks.framestream:FrameStreamTask",
    "glyphstream": "inner.tasks.glyphstream:GlyphStreamTask",
}
CUSTOM_PREFIX = "custom:"


def is_qa(name: str) -> bool:
    return name in QA_TASKS or str(name).startswith(CUSTOM_PREFIX)


def module(name: str):
    """The family: an object with ``split(name)``, ``seeds_for(name, passes)``, ``task_id_of(seed)``, ``SPLITS`` and
    optionally ``PROPOSER_NOTE`` (facts about the task shown to the proposer)."""
    if str(name).startswith(CUSTOM_PREFIX):
        from inner.tasks.custom import family
        return family(name)
    return importlib.import_module(QA_TASKS[name].split(":")[0])


def make(name: str, task_id: int):
    """One task (one question) of the family."""
    if str(name).startswith(CUSTOM_PREFIX):
        return module(name).make(int(task_id))
    mod, cls = QA_TASKS[name].split(":")
    return getattr(importlib.import_module(mod), cls)(int(task_id))
