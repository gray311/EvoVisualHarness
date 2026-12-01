"""BabyVision's judge for hermit's search (``judge.mode: host``): the gateway scores the reply
(``POST <gateway>/t/<tag>/score``, ``bv_common.score``'s rule: BabyVision's answer extraction, exact match, the official
LLM judge), so no answer is held anywhere the run can read. The feedback says right or wrong, never the answer.

Environment: HERMIT_GATEWAY (the gateway directory: ``addr`` and ``token``) and HERMIT_TAG (the run's tag).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests

GATEWAY = Path(os.environ["HERMIT_GATEWAY"])
URL = (GATEWAY / "addr").read_text().strip() + f"/t/{os.environ.get('HERMIT_TAG', 'hermit')}/score"
TOKEN = (GATEWAY / "token").read_text().strip()


def score(task: dict, output) -> dict:
    reply = output.output if isinstance(output.output, str) else ""
    last = ""
    for attempt in range(6):
        try:
            r = requests.post(URL, json={"task_id": int(task["bv_id"]), "text": reply},
                              headers={"Authorization": f"Bearer {TOKEN}"}, timeout=900)
            if r.status_code == 200:
                v = r.json()
                feedback = ("correct" if v["correct"] else
                            "wrong" if v["answer_found"] else "wrong: the final reply has no \\boxed{} answer")
                return {"score": float(v["correct"]), "feedback": feedback, "judged": v["judged"]}
            last = f"http {r.status_code}: {r.text[:200]}"
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}: {exc}"[:200]
        time.sleep(min(60.0, 5.0 * 2 ** attempt))
    raise RuntimeError(f"the gateway did not score the reply: {last}")      # hermit records a judge error
