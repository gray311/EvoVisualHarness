#!/usr/bin/env python3
"""Paper Table 4 (BabyVision): the rows this repository can run - Base, VISTA and EvoVisualHarness - on VISTA's 39
Visual Tracking questions, 2 passes each, as VISTA reports them (the 14 selection questions the evolved methods search
on and the 25 held-out ones, measured apart and shown apart too), each visual harness also with its views blacked out.
The table reads the first 2 passes of every measurement, so one made with more passes serves as well.

    python scripts/paper/babyvision_table4.py run       # every arm not measured yet (idempotent), then the summary
    python scripts/paper/babyvision_table4.py measure [NAME=HARNESS ...]   # Base, VISTA (and finished harnesses) only
    python scripts/paper/babyvision_table4.py import NAME ALL.json [BLACK.json]   # a harness measured on all 39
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
PASSES = 2                                  # passes per question the table reads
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
    """A harness on all 39 questions (the selection and the held-out questions as two measurements), and a visual
    harness also with its views blacked out."""
    measure(f"{name}_selection", pkg, "paper_selection", PASSES)
    measure(f"{name}_heldout", pkg, "paper_heldout", PASSES)
    if visual:
        measure(f"{name}_selection_twin_black", pkg, "paper_selection", PASSES, twin="black")
        measure(f"{name}_heldout_twin_black", pkg, "paper_heldout", PASSES, twin="black")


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
def _rollouts(*tags: str) -> list[dict] | None:
    """The scored rollouts of the measurements' first PASSES passes, all of the measurements present, else None."""
    paths = [MEAS / f"{tag}.json" for tag in tags]
    if not all(p.exists() for p in paths):
        return None
    return [r for p in paths for r in json.loads(p.read_text())["rollouts"]
            if not r.get("crashed") and r.get("pass", r["seed"] // 10000) < PASSES]


def _acc(*tags: str) -> dict | None:
    rs = _rollouts(*tags)
    if not rs:
        return None
    out = {"n": len(rs), "Overall": 100 * st.mean(r["best_score"] for r in rs)}
    for sub, short in SUBTYPES:
        xs = [r["best_score"] for r in rs if r.get("subtype") == sub]
        out[short] = 100 * st.mean(xs) if xs else None
    return out


def _row(name: str) -> dict:
    """A row's cells: all 39 questions and their views blacked out; the selection and held-out parts; the held-out
    twins (black, and swap where measured)."""
    row = {"all": _acc(f"{name}_selection", f"{name}_heldout"),
           "all_black": _acc(f"{name}_selection_twin_black", f"{name}_heldout_twin_black"),
           "selection": _acc(f"{name}_selection"), "heldout": _acc(f"{name}_heldout")}
    if row["all"] and row["all_black"]:
        row["delta_all_black"] = row["all_black"]["Overall"] - row["all"]["Overall"]
    for twin in ("swap", "black"):
        t = _acc(f"{name}_heldout_twin_{twin}")
        row[f"twin_{twin}"] = t
        if t and row["heldout"]:
            row[f"delta_{twin}"] = t["Overall"] - row["heldout"]["Overall"]
    return row


def _mean_rows(rows: list[dict]) -> dict:
    """The mean of independent runs, cell by cell (cells missing in any run stay missing)."""
    out: dict = {}
    for key in ("all", "all_black", "selection", "heldout", "twin_swap", "twin_black"):
        cells = [r.get(key) for r in rows]
        if all(cells):
            out[key] = {k: st.mean(c[k] for c in cells) for k in ("Overall", "Connect", "Maze", "n")
                        if all(c.get(k) is not None for c in cells)}
    for key in ("delta_swap", "delta_black", "delta_all_black"):
        ds = [r.get(key) for r in rows]
        if all(d is not None for d in ds):
            out[key] = st.mean(ds)
    return out


def summary() -> dict:
    """table4.{md,tex,json}: the table on all 39 questions (VISTA's own report), with the held-out part beside it - the
    evolved methods search on the 14 selection questions - and, in the .md, the split by part and the twins."""
    rows = {}
    for name, tag, visual in BASELINES:
        r = _row(tag)
        if name in ("Base", "VISTA") or r["all"] or r["selection"] or r["heldout"]:
            rows[name] = {**r, "visual": visual}
    runs = [_row(f"evh_{n}") for n in RUNS]
    for n, r in zip(RUNS, runs):
        if r["all"] or r["heldout"]:
            rows[f"EvoVisualHarness ({n})"] = {**r, "visual": True}
    if all(r["heldout"] for r in runs):
        rows["EvoVisualHarness (mean of 2 runs)"] = {**_mean_rows(runs), "visual": True}
    for p in sorted(MEAS.glob("evh_*_heldout.json")):     # finished harnesses measured or imported (measure, import)
        name = p.stem[len("evh_"):-len("_heldout")]
        if name not in RUNS:
            rows[f"EvoVisualHarness ({name})"] = {**_row(f"evh_{name}"), "visual": True}
    f = lambda x: "--" if x is None else f"{x:.1f}"             # noqa: E731
    main = ["| Method | Visual | Connect | Maze | **Overall** | of which held-out | Views blanked | Δ |",
            "|" + "---|" * 8]
    split = ["| Method | Sel. Connect | Sel. Maze | Sel. Overall | Held Connect | Held Maze | Held Overall | "
             "Twin (swap) held | Δ | Twin (black) held | Δ |", "|" + "---|" * 11]
    tex = []
    for name, r in rows.items():
        a, ab, s, h = (r.get(k) or {} for k in ("all", "all_black", "selection", "heldout"))
        ts, tb = r.get("twin_swap") or {}, r.get("twin_black") or {}
        twin = (lambda x: f(x)) if r["visual"] else (lambda x: "N/A")      # noqa: E731
        cells = [f(a.get("Connect")), f(a.get("Maze")), f(a.get("Overall")), f(h.get("Overall")),
                 twin(ab.get("Overall")), twin(r.get("delta_all_black"))]
        main.append(f"| {name} | {'✓' if r['visual'] else '✗'} | " + " | ".join(cells) + " |")
        tex.append(f"{name} & {'$\\checkmark$' if r['visual'] else '$\\times$'} & "
                   + " & ".join(cells[:3] + cells[4:]) + f" \\\\  % held-out {cells[3]}")
        split.append(f"| {name} | " + " | ".join([
            f(s.get("Connect")), f(s.get("Maze")), f(s.get("Overall")), f(h.get("Connect")), f(h.get("Maze")),
            f(h.get("Overall")), twin(ts.get("Overall")), twin(r.get("delta_swap")), twin(tb.get("Overall")),
            twin(r.get("delta_black"))]) + " |")
    (OUT / "table4.json").write_text(json.dumps(rows, indent=1))
    (OUT / "table4.md").write_text(f"All 39 questions x {PASSES} passes (VISTA's report), the held-out 25 of them "
                                   f"beside it:\n\n" + "\n".join(main) + f"\n\nBy part (x {PASSES}):\n\n"
                                   + "\n".join(split) + "\n")
    (OUT / "table4.tex").write_text(f"% All 39 questions x {PASSES}: Connect, Maze, Overall; views blanked (black): "
                                    "Overall, Delta\n" + "\n".join(tex) + "\n")
    print("\n".join(main), flush=True)
    return rows


def import_all(name: str, measured: Path, blacked: Path | None = None) -> int:
    """A finished harness measured earlier on all 39 questions (a run_harness result on paper_all), written as the
    measurements evh_<name>_selection / _heldout (and, from its black-twin result, _selection_twin_black /
    _heldout_twin_black), so the table reads it as any other row."""
    from inner.tasks.babyvision import split
    held = set(split("paper_heldout"))
    for path, suffix in ((measured, ""), (blacked, "_twin_black")):
        if path is None:
            continue
        data = json.loads(Path(path).read_text())
        for part, keep in (("selection", lambda t: t not in held), ("heldout", lambda t: t in held)):
            rs = [r for r in data["rollouts"] if keep(r["task_id"])]
            scored = [r["best_score"] for r in rs if not r.get("crashed")]
            out = {**{k: v for k, v in data.items() if k != "rollouts"}, "split": f"paper_{part}",
                   "imported_from": str(path), "n": len(rs), "n_ok": len(scored),
                   "mean": st.mean(scored) if scored else None, "rollouts": rs}
            (MEAS / f"evh_{name}_{part}{suffix}.json").write_text(json.dumps(out, indent=1))
    summary()
    return 0


def measure_fixed(harnesses: list[str]) -> int:
    """The rows that need no evolution - Base and VISTA - and any finished harness given as NAME=PATH (measured under
    the tag evh_NAME), every arm not measured yet; then the summary."""
    MEAS.mkdir(parents=True, exist_ok=True)
    arms_for("base", SRC / "inner" / "harness", visual=False)
    arms_for("vista", SRC / "inner" / "baselines" / "vista_qa", visual=True)
    for item in harnesses:
        name, path = item.split("=", 1)
        arms_for(f"evh_{name}", Path(path), visual=True)
    summary()
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "run":
        sys.exit(run_all())
    if cmd == "measure":
        sys.exit(measure_fixed(sys.argv[2:]))
    if cmd == "import":
        sys.exit(import_all(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) > 4 else None))
    if cmd == "budget":
        sys.exit(0 if budget() else 1)
    summary()
