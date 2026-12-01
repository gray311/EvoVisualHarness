"""ViewCraft's reward for the BabyVision search (``scorer: score.py:score`` in the run's task.yaml; ``prepare`` copies
this file into the task directory): the gateway scores the reply (``POST <gateway>/t/viewcraft/score``, the rule of
``bv_common.score``; ``loose``: ViewCraft's answer field is the answer itself unless it holds a \\boxed{} answer), so no
answer is held anywhere the run can read. A row's ``answer`` is its question's id, never its answer.

Environment: VIEWCRAFT_SCORE_URL and VIEWCRAFT_GATEWAY_TOKEN (set by run_viewcraft.py train).
"""
from __future__ import annotations

import os
import time

import requests


def score(prediction, answer, item) -> float:
    last = ""
    for attempt in range(6):
        try:
            r = requests.post(os.environ["VIEWCRAFT_SCORE_URL"],
                              json={"task_id": int(answer), "text": prediction or "", "loose": True},
                              headers={"Authorization": f"Bearer {os.environ['VIEWCRAFT_GATEWAY_TOKEN']}"},
                              timeout=(30, 1800))
            if r.status_code == 200:
                return float(r.json()["correct"])
            last = f"http {r.status_code}: {r.text[:200]}"
            if r.status_code in (401, 403, 404):           # not a scorable question, or not this gateway: no retry
                break
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}: {exc}"[:200]
        time.sleep(min(60.0, 5.0 * 2 ** attempt))
    raise RuntimeError(f"the gateway did not score the reply: {last}")   # ViewCraft stops the run; resume it
