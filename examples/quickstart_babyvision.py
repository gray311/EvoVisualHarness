#!/usr/bin/env python3
"""Evolve a visual harness for BabyVision visual tracking with the paper's protocol, then measure it on the 25 held-out
questions with its evidence twin.

    python3 scripts/setup/setup_dataset.py --babyvision        # once: the pinned VISTA and BabyVision checkouts
    python examples/quickstart_babyvision.py                     # 3 rounds x 4 proposals on the 14 selection questions
    python examples/quickstart_babyvision.py --rounds 1 --proposals 2 --name smoke
"""
import argparse

import evovisualharness as evh


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--proposals", type=int, default=4)
    ap.add_argument("--name", default="babyvision")
    args = ap.parse_args()

    task = evh.examples.babyvision.init_task()          # gate: paper_selection (14 x 2 passes); held out: paper_heldout
    result = evh.optimize(task, rounds=args.rounds, proposals_per_round=args.proposals, name=args.name)
    print("Evolved harness:", result.best_harness_path)
    for blank in (False, True):
        row = evh.run_harness(result.best_harness_path, task, split="paper_heldout", passes=3, blank_visual=blank)
        print(f"held-out {'evidence twin' if blank else 'accuracy'}: {row['mean']:.3f} over {row['n_ok']} rollouts")


if __name__ == "__main__":
    main()
