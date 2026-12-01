---
name: discovery-optimization
description: Iteratively improve a program to maximize an automatic evaluator score under a fixed evaluation budget, through the edit_solution / evaluate_solution / finish tools.
---

# Discovery optimization

One tool call per turn: `edit_solution` to change the program, then `evaluate_solution`
to score it. `combined_score` is higher-is-better; the best version is retained
automatically, so you never lose progress.

Start by reading what the score rewards. Restate the objective, the hard constraints the
evaluator checks (validity is 0 when a constraint is violated or the program errors), and
the time limit. The entry function's name and outputs are fixed and must survive every edit.

Spend evaluations like a budget. Each edit must encode one concrete hypothesis: change the
construction or algorithm, not cosmetics. After an evaluation, treat the returned score,
validity, diagnostics and error text as evidence, and reason from them before the next edit.

Prefer targeted SEARCH/REPLACE diffs over rewriting the program. Reserve a full rewrite for
a genuine structural change.

Recover deliberately. `validity = 0` with an error means the program crashed or violated a
constraint: fix that specific cause and keep the rest. A valid but lower score means the
idea was worse: return to the approach behind `best_score` and try a genuinely different
direction. Do not repeat an edit that already scored.

Prefer explicit constructions the evaluator can score quickly over open-ended internal
search that may hit the time limit; keep any bounded search well inside it.

When few evaluations remain, consolidate on the most promising line. When the budget is
exhausted or you cannot beat `best_score`, call `finish` with a one-line summary. Never
fabricate a score - only a returned `evaluate_solution` result counts.
