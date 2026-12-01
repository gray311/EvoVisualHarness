"""The judge of the final measurements (``run_hermit.py final``): it scores nothing - the replies are scored afterwards,
outside the run, by ``bv_common.collect`` - and only keeps the reply, so a held-out answer is never anywhere the run
can read."""
from __future__ import annotations


def score(task: dict, output) -> dict:
    return {"score": 0.0, "feedback": "recorded"}
