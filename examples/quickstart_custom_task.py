#!/usr/bin/env python3
"""README Quick Start as a script: evolve a visual harness for YOUR task from a description and a train batch.

    python examples/quickstart_custom_task.py --examples my_task.jsonl --description "..." --name my-task
    python examples/quickstart_custom_task.py --examples my_task.jsonl --name my-task --rounds 1 --proposals 2   # smallest run
    python examples/quickstart_custom_task.py --examples my_task.jsonl --name my-task --dry-run                 # resolve only

``my_task.jsonl`` holds one example per line, image paths relative to the file:
    {"image": "imgs/001.png", "question": "Which path reaches the exit? (A) ... (B) ...", "answer": "B", "type": "maze"}
Lines with "split": "test" are kept out of the loop. Models and the endpoint come from config/local.env.
"""
import argparse
import json
from pathlib import Path

import evovisualharness as evh


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", required=True, help="a JSONL file of examples")
    ap.add_argument("--description", default="", help="what the task is, in a few sentences (shown to the proposer)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--answer", choices=("exact", "judge"), default="exact")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--proposals", type=int, default=4, help="candidate harnesses per round (K)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = Path(args.examples).resolve()
    rows = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    for r in rows:                                         # paths relative to the JSONL file
        if "image" in r:
            r["image"] = str(src.parent / r["image"])
        if "frames" in r:
            r["frames"] = [str(src.parent / f) for f in r["frames"]]
    train = [r for r in rows if r.get("split") != "test"]
    test = [r for r in rows if r.get("split") == "test"]
    task = evh.Task.from_examples(args.name, args.description, train, test_batch=test, answer=args.answer)
    print(f"task {task.title}: {len(train)} training examples (feedback / gate halves), {len(test)} held out")

    result = evh.optimize(task, rounds=args.rounds, proposals_per_round=args.proposals, dry_run=args.dry_run)
    if args.dry_run:
        print("dry run; run dir:", result.run_dir, "library:", result.library_path)
        return
    print("Evolved harness:", result.best_harness_path)
    print(f"In-loop score on the gate questions: {result.best_score}")
    print("Visual harness library:", result.library_path, f"({len(result.library()['harnesses'])} harnesses)")
    if test:
        for blank in (False, True):
            row = evh.run_harness(result.best_harness_path, task, split="test", blank_visual=blank)
            print(f"held-out {'evidence twin' if blank else 'accuracy'}: {row['mean']}")


if __name__ == "__main__":
    main()
