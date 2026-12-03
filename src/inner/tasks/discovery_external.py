"""Discovery tasks scored by the benchmark's own evaluator, in an interpreter of its own.

cp26 and the EngiBench problems are scored in this process: the candidate returns arrays and a verifier in
discovery_problems.py turns them into a number. The tasks here cannot work that way. Their scorers are the benchmarks'
own code, they need packages this repo does not carry (spiceypy, rdkit, vina, torch), and one evaluation takes minutes
rather than seconds. Each therefore runs through ``.deps/discovery``: pinned upstream sources, an interpreter with
their dependencies, and a runner under ``inner/evaluation/runners`` that writes one JSON record
(``score``/``valid``/``diagnostics``/``payload``).

Using the upstream scorer is the point rather than a convenience. Figure 2 plots these scores against published
values, so the number we report has to come from the pipeline that produced them; where a runner reimplements the
metric for speed, ``scripts/discovery/verify.py`` checks it against the upstream evaluator on the upstream released
best program before the task may be used.

Splits: a task that has a held-out split scores the search split in the loop and the held-out split only when the
figure is drawn, so the executor is never shown the number the figure reports.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from inner.tasks.discovery_problems import REPO, Task  # noqa: E402

DISCOVERY_ROOT = os.environ.get("EVH_DISCOVERY_ROOT") or os.path.join(REPO, ".deps", "discovery")
DISCOVERY_PY = os.path.join(DISCOVERY_ROOT, "venv", "bin", "python")
SIMPLETES = os.path.join(DISCOVERY_ROOT, "src", "simpletes")
HYRA = os.path.join(DISCOVERY_ROOT, "src", "hyra")
RUNNERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation", "runners")


def upstream(*parts: str) -> str:
    return os.path.join(SIMPLETES, "datasets", *parts)


class ExternalTask(Task):
    """A task whose score comes from a runner executed in the discovery interpreter.

    ``runner`` is the script under inner/evaluation/runners; ``timeout`` is wall-clock seconds for one evaluation (the
    upstream evaluators enforce their own budgets inside it). ``rules`` replaces the numpy-only, 20-second contract of
    the in-process tasks, and ``contract`` states what the evaluator calls, because these programs do not all expose a
    single no-argument entry point.
    """

    runner: str
    timeout: float = 1800.0
    rules: str = ""
    contract: str = ""
    held_out: bool = False      # whether --test scores a split the search never sees

    def command(self, candidate: str, out: str, test: bool = False) -> list[str]:
        cmd = [DISCOVERY_PY, "-I", os.path.normpath(os.path.join(RUNNERS, self.runner)), candidate, out]
        return cmd + (["--test"] if test else [])


# ------------------------------------------------------------------------------------- u-shaped scaling law


class UShapeScalingLaw(ExternalTask):
    name = "u_shape"
    entry = "fit_scaling_law / scaling_law_func"
    runner = "u_shape.py"
    timeout = 1200.0
    held_out = True
    objective = ("Discover a scaling law, with at most 6 parameters, for how large language models' Brier score on "
                 "easy questions changes with compute: the curve is not monotone, it worsens with scale before it "
                 "improves again.")
    background = (
        "Task: the data are 389 (log_flops, brier_score) points in 9 benchmark groups, where log_flops is log10 of "
        "FLOPs in units of 1e21 and brier_score is negative (more negative is better). Fit one parameter vector per "
        "group and predict that group's points.\n"
        "Program contract: define `scaling_law_func(data_points, params)` taking an (N, 1) array of log_flops and "
        "returning N predictions, and `fit_scaling_law(data_points, loss_values)` returning at most 6 parameters. "
        "`scaling_law_func` may not use input-dependent statistics of `data_points` (no median, min, max and the "
        "like): it must be a law, not a lookup.\n"
        "Score = R^2 = 1 - MSE/Var over every group's points pooled together, so 1.0 is perfect and 0.0 is no better "
        "than predicting the mean. It is an EXTRAPOLATION score: within each group the law is fitted on the smaller "
        "models and scored only on the larger ones it has not seen, because the point of a scaling law is to predict "
        "past the data. A form that fits every point and then bends away above the fitted range scores far below "
        "zero. The U-shape is the difficulty: a single power law cannot bend twice.\n"
        "Feedback: R^2 overall and per group, the worst-fitting groups, and for each group the fitted points, the "
        "scored points and the curve."
    )
    rules = ("Program rules: the evaluator imports your program in an interpreter where numpy, scipy and the Python "
             "standard library are available, and fitting all 9 groups must finish within 600 seconds. Return a "
             "complete, self-contained Python program.")
    contract = "The evaluator imports your program and calls `fit_scaling_law` then `scaling_law_func` per group."

    def __init__(self):
        self.seed_program = open(upstream("scaling_law", "easy_question_scaling_law", "init_program.py")).read()

    def render(self, p, path):
        groups = p["groups"]
        n = len(groups)
        cols = 3
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.5 * rows), dpi=100, squeeze=False)
        for ax, g in zip(axes.ravel(), groups):
            x, y, pred = np.array(g["log_flops"]), np.array(g["brier_score"]), np.array(g["predicted"])
            fx, fy = np.array(g.get("fit_log_flops", [])), np.array(g.get("fit_brier_score", []))
            if fx.size:
                ax.plot(fx, fy, "o", ms=3.0, color="#8a8a8a", label="fitted on")
                ax.axvline(0.5 * (fx.max() + x.min()), color="#b0b0b0", lw=0.8, ls=":")
            ax.plot(x, y, "o", ms=4.0, color="#2b6cb0", label="scored on")
            ax.plot(g.get("curve_log_flops", x), g.get("curve_predicted", pred), "-", lw=1.8,
                    color="#d03b3b", label="law")
            lo, hi = np.percentile(np.concatenate([y, fy]) if fy.size else y, [0, 100])
            pad = 0.35 * (hi - lo + 1e-6)
            ax.set_ylim(lo - pad, hi + pad)                 # a wild extrapolation must not flatten the data
            ax.set_title(str(g["group"])[:26], fontsize=8)
            ax.tick_params(labelsize=7)
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        axes[0][0].legend(fontsize=7)
        fig.suptitle(f"pooled R^2 = {p['r2']:.4f}   (x = log10 FLOPs/1e21, y = Brier score)", fontsize=10)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


# ------------------------------------------------------------------------------------------------ PARP1


class Parp1Docking(ExternalTask):
    name = "parp1"
    entry = "design_molecules"
    runner = "parp1.py"
    timeout = 5400.0            # 25 molecules at 1-3 CPU-minutes each, less whatever the shared cache already holds
    objective = ("Design drug-like molecules that bind the PARP1 target, scored by the DOCKSTRING joint objective "
                 "`Vina score + 10 * (1 - QED)`, which rewards binding strength and drug-likeness at once.")
    background = (
        "Task: return up to 25 molecules as SMILES strings. Each is docked into the standard DOCKSTRING PARP1 "
        "receptor (RDKit ETKDG conformer at seed 42, MMFF optimisation, AutoDock Vina at exhaustiveness 8, fixed box) "
        "and scored by `objective = Vina + 10 * (1 - QED)`, where LOWER is better. The reported quantity is the mean "
        "objective of your best three molecules.\n"
        "Program contract: define `design_molecules()` returning a list of SMILES strings. Anything RDKit cannot "
        "parse is dropped, duplicates are collapsed by canonical SMILES, and only the first 25 survive.\n"
        "Score = -(mean objective of the best three), so higher is better. For scale: olaparib, an approved PARP1 "
        "inhibitor, reaches -9.77 on this objective, and the best published automated result is -10.60.\n"
        "The two halves of the objective pull against each other: adding bulk usually improves the Vina score and "
        "costs QED, and 10 * (1 - QED) is worth up to 10 points.\n"
        "Feedback: the best molecules with their Vina score, QED and objective, and what failed to dock."
    )
    rules = ("Program rules: the evaluator imports your program in an interpreter where RDKit, numpy, scipy and the "
             "Python standard library are available; it docks the molecules itself, so your program only has to "
             "return them and should finish in seconds. Return a complete, self-contained Python program.")
    contract = "The evaluator imports your program and calls `design_molecules()`, then docks what it returns."

    def __init__(self):
        self.seed_program = (
            '"""Propose candidate PARP1 binders as SMILES."""\n\n\n'
            "def design_molecules():\n"
            '    """Return up to 25 SMILES strings to dock."""\n'
            "    return [\n"
            '        "O=C(c1ccccc1)N1CCN(C(=O)C2CC2)CC1",\n'
            '        "O=C1NN=Cc2ccccc21",\n'
            "    ]\n")

    def render(self, p, path):
        mols = p["molecules"]
        dock = np.array([m["dock"] for m in mols])
        qed = np.array([m["qed"] for m in mols])
        obj = np.array([m["objective"] for m in mols])
        fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=100)
        gx = np.linspace(min(dock.min(), -14) - 0.5, max(dock.max(), -6) + 0.5, 200)
        gy = np.linspace(0, 1, 200)
        gxx, gyy = np.meshgrid(gx, gy)
        cs = ax.contour(gxx, gyy, gxx + 10 * (1 - gyy), levels=10, colors="#cccccc", linewidths=0.8)
        ax.clabel(cs, fontsize=6, fmt="%.0f")
        order = np.argsort(obj)
        sc = ax.scatter(dock, qed, c=obj, cmap="viridis_r", s=48, edgecolor="#0b0b0b", lw=0.5, zorder=3)
        for rank, i in enumerate(order[:3], 1):
            ax.annotate(f"#{rank} {obj[i]:.2f}", (dock[i], qed[i]), textcoords="offset points",
                        xytext=(6, 6), fontsize=8, color="#d03b3b", zorder=4)
        fig.colorbar(sc, ax=ax, label="objective = Vina + 10(1-QED), lower is better")
        ax.set_xlabel("Vina score (kcal/mol)")
        ax.set_ylabel("QED (drug-likeness)")
        ax.set_title(f"{len(mols)} docked molecules   best-3 mean = {p['top3_mean']:.3f}\n"
                     f"grey contours = equal objective", fontsize=10)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


# ------------------------------------------------------------------------------------------------ ZNAA


class ZonedCompilation(ExternalTask):
    name = "znaa"
    entry = "run_code"
    runner = "znaa.py"
    timeout = 3600.0
    held_out = True             # --test is the full 36-circuit set the published comparison uses
    objective = ("Write the placer of a compiler for a zoned neutral-atom quantum computer: assign every qubit a "
                 "(zone, x, y) site at each stage so the machine executes the circuit faster and with higher "
                 "fidelity than the ZAC baseline.")
    rules = ("Program rules: the evaluator imports your program with the benchmark's own modules on the path, so "
             "`from utils_ae import *` works and numpy and scipy are available. One evaluation compiles every "
             "benchmark circuit, which takes minutes. Return a complete, self-contained Python program.")
    contract = ("The evaluator imports your program and calls `run_code()`, which must return the four pipeline "
                "classes; only the `Placer` is yours to change.")

    def __init__(self):
        task = upstream("znaa", "znaa")
        self.seed_program = open(os.path.join(task, "init_program.py")).read()
        self.background = (open(os.path.join(task, "znaa.txt")).read().strip() + "\n\n"
                           "Scoring: each circuit scores 0.5 * (ln(baseline_time / your_time) + "
                           "ln(baseline_neglog_fidelity / your_neglog_fidelity)) against a cached ZAC baseline, and "
                           "a circuit that fails to compile scores -1.0. `combined_score` is their mean, so it is 0 "
                           "when you match ZAC and positive when you beat it. The search scores the 19 benchmark "
                           "circuits of at most 25 qubits; the reported number is the geometric mean execution time "
                           "over the full 36-circuit evaluation set, where ZAC reaches 29187.7 us.\n"
                           "Feedback: combined_score, the time and fidelity improvements, how many circuits "
                           "compiled, where the compiler spent its own time, and the best and worst circuits.")

    def render(self, p, path):
        rows = [r for r in p.get("circuits") or [] if r.get("circuit")]
        fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=100)
        if rows:
            def num(r, k):
                try:
                    return float(r.get(k))
                except (TypeError, ValueError):
                    return 0.0
            rows = sorted(rows, key=lambda r: num(r, "score"))
            names = [str(r["circuit"]) for r in rows]
            scores = np.array([num(r, "score") for r in rows])
            colors = ["#d03b3b" if s < 0 else "#2b6cb0" for s in scores]
            ax.barh(range(len(rows)), scores, color=colors)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels(names, fontsize=7)
            ax.axvline(0, color="#52514e", lw=1)
            ax.set_xlabel("per-circuit score (0 = ZAC, red = worse than ZAC)")
        else:
            ax.text(0.5, 0.5, "no circuit compiled", ha="center", va="center", color="#d03b3b")
            ax.axis("off")
        g, b = p.get("geomean_time_us"), p.get("baseline_geomean_time_us")
        title = f"{p.get('circuit_set', '')}   combined_score = {p.get('score', 0):.4f}"
        if g and b:
            title += f"\ngeometric mean execution time {g:,.0f} us  vs ZAC {b:,.0f} us"
        ax.set_title(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


EXTERNAL_TASKS = {t.name: t for t in (UShapeScalingLaw, Parp1Docking, ZonedCompilation)}
