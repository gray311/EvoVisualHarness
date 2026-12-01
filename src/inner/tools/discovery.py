"""The task's own interface: edit the program, evaluate it, finish. Every harness keeps these.

They are to a discovery task what `play` is to ARC - the task, not the harness - so the proposer
cannot remove them. Signatures follow HarnessTTT's inner/harness/tools/discovery.py.
All tools here and in custom_tools/ share one signature: run(ctx, args) -> str.
"""
from __future__ import annotations

import json


def edit_solution(ctx, args) -> str:
    return ctx.stage_edit(str(args.get("code", "")))


def evaluate_solution(ctx, args) -> str:
    return json.dumps(ctx.evaluate())


def finish(ctx, args) -> str:
    ctx.log(f"finish: {str(args.get('summary', ''))[:300]}")
    return json.dumps({"finished": True, "best_score": round(ctx.best_score(), 6)})
