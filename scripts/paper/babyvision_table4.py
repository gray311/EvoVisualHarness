#!/usr/bin/env python3
"""Paper Table 4 (BabyVision): the rows this repository can run - Base, VISTA and EvoVisualHarness - on VISTA's 39
Visual Tracking questions: the 14 selection questions (2 passes) and the 25 held-out questions (3 passes), each visual
harness also with its views replaced (the evidence twin: another question's views, and black views).

    python scripts/paper/babyvision_table4.py run       # every arm not measured yet (idempotent), then the summary
    python scripts/paper/babyvision_table4.py budget    # the optimization baselines' rollout budget, from the runs
    python scripts/paper/babyvision_table4.py summary   # the table from what is measured (every row measured so far)

EvoVisualHarness is evolved twice, independently (config/pipelines/babyvision.yaml: 3 rounds x 4 proposals on the 14
selection questions), and each final harness is measured; the table reports both runs and their mean. Results go to
$RUN_ROOT/<campaign>/ (default runs/paper_bv/): measurements/<arm>.json, the evolve runs, table4.{json,md,tex}.
Needs the pinned VISTA and BabyVision checkouts (scripts/setup/setup_dataset.py --babyvision).
"""
from __future__ import annotations

import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

REPO = Path(os.environ.get("EVH_ROOT") or Path(__file__).resolve().parents[2])
SRC = Path(os.environ.get("EVH_SRC") or REPO / "src")
sys.path.insert(0, str(SRC))
CAMPAIGN = os.environ.get("EVH_CAMPAIGN", "paper_bv")
OUT = Path(os.environ.get("RUN_ROOT") or REPO / "runs") / CAMPAIGN
MEAS = OUT / "measurements"
RUNS = ("bv_a", "bv_b")
PARALLEL = int(os.environ.get("EVH_PARALLEL", "24"))              # baseline and final measurements
EVOLVE_PARALLEL = int(os.environ.get("EVH_EVOLVE_PARALLEL", "32"))   # each evolve run
SUBTYPES = (("Connect the lines", "Connect"), ("Maze", "Maze"))
# the table's other rows, in its order: (name, measurement tag, a visual harness: has the evidence-twin columns); the
# external baselines are measured by scripts/paper/baselines/* into the same measurements/ directory
BASELINES = (("Base", "base", False), ("Claude Code", "claude_code", False), ("OpenCode", "opencode", False),
             ("VISTA", "vista", True), ("PyVision", "pyvision", True), ("GEPA", "gepa", False),
             ("Meta-Harness", "meta_harness", False), ("VisualEvolve", "visualevolve", True),
             ("ViewCraft", "viewcraft", True))


def measure(tag: str, harness: Path, split: str, passes: int, twin: str | None = None) -> None:
    """One arm: a harness on a split, or its evidence twin ("swap" or "black"). Skipped when already measured."""
    out = MEAS / f"{tag}.json"
    if out.exists():
        print(f"skip {tag}: measured", flush=True)
        return
    os.environ["EVH_TWIN_MODE"] = twin or "swap"          # read by the spawned rollout processes
    from inner.cli.run_harness import run
    run(harness, "babyvision", split=split, passes=passes, parallel=PARALLEL, blank_visual=twin is not None, out=out)


def arms_for(name: str, pkg: Path, visual: bool) -> None:
    measure(f"{name}_selection", pkg, "paper_selection", 2)
    measure(f"{name}_heldout", pkg, "paper_heldout", 3)
    if visual:
        measure(f"{name}_heldout_twin_swap", pkg, "paper_heldout", 3, twin="swap")
        measure(f"{name}_heldout_twin_black", pkg, "paper_heldout", 3, twin="black")


def budget() -> int | None:
    """The rollout budget of the optimization baselines: the executor rollouts one EvoVisualHarness run made on the
    selection questions (evidence twins and confirmations included; state.json ``executor_rollouts``), averaged over
    the runs, written to budget.json."""
    spent = {}
    for name in RUNS:
        state = OUT / name / "state.json"
        if state.exists():
            spent[name] = json.loads(state.read_text()).get("executor_rollouts")
    done = [v for v in spent.values() if v]
    b = round(st.mean(done)) if done else None
    (OUT / "budget.json").write_text(json.dumps({"runs": spent, "rollouts": b}, indent=1))
    print(f"executor rollouts per EvoVisualHarness run: {spent} -> the baselines' budget: {b}", flush=True)
    return b


def final_of(run: str) -> Path | None:
    state = OUT / run / "state.json"
    return Path(json.loads(state.read_text())["incumbent"]) if state.exists() else None


def run_all() -> int:
    MEAS.mkdir(parents=True, exist_ok=True)
    # two independent evolve runs of the same configuration, started first (they take longest), in parallel with the
    # baseline measurements
    procs = {}
    for name in RUNS:
        state = OUT / name / "state.json"
        if state.exists() and json.loads(state.read_text()).get("round", 0) >= 3:
            print(f"skip evolve {name}: done", flush=True)
            continue
        cmd = [sys.executable, "-u", str(SRC / "pipeline.py"), str(REPO / "config" / "pipelines" / "babyvision.yaml"),
               "--name", name, "--campaign", CAMPAIGN, "--run-root", str(OUT.parent), "--parallel", str(EVOLVE_PARALLEL)]
        print("===", " ".join(cmd), flush=True)
        procs[name] = subprocess.Popen(cmd)
    arms_for("base", SRC / "inner" / "harness", visual=False)
    arms_for("vista", SRC / "inner" / "baselines" / "vista_qa", visual=True)
    failed = [name for name, p in procs.items() if p.wait() != 0]
    if failed:
        print(f"evolve runs failed: {failed} - their finals are not measured", flush=True)
    for name in RUNS:
        pkg = final_of(name)
        if pkg is not None and name not in failed:
            arms_for(f"evh_{name}", pkg, visual=True)
    summary()
    return 1 if failed else 0


# ----------------------------------------------------------------------------------------------------------------------
# the table
# ----------------------------------------------------------------------------------------------------------------------
def _acc(tag: str) -> dict | None:
    p = MEAS / f"{tag}.json"
    if not p.exists():
        return None
    rs = [r for r in json.loads(p.read_text())["rollouts"] if not r.get("crashed")]
    if not rs:
        return None
    out = {"n": len(rs), "Overall": 100 * st.mean(r["best_score"] for r in rs)}
    for sub, short in SUBTYPES:
        xs = [r["best_score"] for r in rs if r.get("subtype") == sub]
        out[short] = 100 * st.mean(xs) if xs else None
    return out


def _row(name: str) -> dict:
    row = {"selection": _acc(f"{name}_selection"), "heldout": _acc(f"{name}_heldout")}
    for twin in ("swap", "black"):
        t = _acc(f"{name}_heldout_twin_{twin}")
        row[f"twin_{twin}"] = t
        if t and row["heldout"]:
            row[f"delta_{twin}"] = t["Overall"] - row["heldout"]["Overall"]
    return row


def _mean_rows(rows: list[dict]) -> dict:
    """The mean of independent runs, cell by cell (cells missing in any run stay missing)."""
    out: dict = {}
    for key in ("selection", "heldout", "twin_swap", "twin_black"):
        cells = [r.get(key) for r in rows]
        if all(cells):
            out[key] = {k: st.mean(c[k] for c in cells) for k in ("Overall", "Connect", "Maze", "n")
                        if all(c.get(k) is not None for c in cells)}
    for twin in ("swap", "black"):
        ds = [r.get(f"delta_{twin}") for r in rows]
        if all(d is not None for d in ds):
            out[f"delta_{twin}"] = st.mean(ds)
    return out


def summary() -> dict:
    rows = {}
    for name, tag, visual in BASELINES:
        r = _row(tag)
        if name in ("Base", "VISTA") or r["selection"] or r["heldout"]:
            rows[name] = {**r, "visual": visual}
    runs = [_row(f"evh_{n}") for n in RUNS]
    for n, r in zip(RUNS, runs):
        rows[f"EvoVisualHarness ({n})"] = {**r, "visual": True}
    if all(r["heldout"] for r in runs):
        rows["EvoVisualHarness (mean of 2 runs)"] = {**_mean_rows(runs), "visual": True}
    f = lambda x: "--" if x is None else f"{x:.1f}"             # noqa: E731
    lines = ["| Method | Sel. Connect | Sel. Maze | Sel. Overall | Held Connect | Held Maze | **Held Overall** | "
             "Twin (swap) Overall | Δ | Twin (black) Overall | Δ |", "|" + "---|" * 11]
    tex = []
    for name, r in rows.items():
        s, h = r.get("selection") or {}, r.get("heldout") or {}
        ts, tb = r.get("twin_swap") or {}, r.get("twin_black") or {}
        twin = (lambda x: f(x)) if r["visual"] else (lambda x: "N/A")      # noqa: E731
        cells = [f(s.get("Connect")), f(s.get("Maze")), f(s.get("Overall")), f(h.get("Connect")), f(h.get("Maze")),
                 f(h.get("Overall")), twin(ts.get("Overall")), twin(r.get("delta_swap")), twin(tb.get("Overall")),
                 twin(r.get("delta_black"))]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
        tex.append(f"{name} & " + " & ".join(cells[:6] + [cells[8], cells[9]]) + r" \\")
    (OUT / "table4.json").write_text(json.dumps(rows, indent=1))
    (OUT / "table4.md").write_text("\n".join(lines) + "\n")
    (OUT / "table4.tex").write_text("% Selection: Connect, Maze, Overall; Held-out: Connect, Maze, Overall; "
                                    "Views blanked (black): Overall, Delta\n" + "\n".join(tex) + "\n")
    print("\n".join(lines), flush=True)
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "run":
        sys.exit(run_all())
    if cmd == "budget":
        sys.exit(0 if budget() else 1)
    summary()
