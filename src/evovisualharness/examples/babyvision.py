"""BabyVision visual tracking, the paper's protocol: VISTA's 39 questions (Maze, Connect the lines), 14 selection /
25 held-out. The loop sees the 14 selection questions (2 passes); report the 25 held-out ones (3 passes).

Needs the pinned VISTA and BabyVision checkouts: ``python3 scripts/setup/setup_dataset.py --babyvision``.
"""
from ..api import Task, load_task


def init_task() -> Task:
    return load_task("babyvision")
