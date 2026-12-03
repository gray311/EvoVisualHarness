"""Score one zoned neutral-atom compilation candidate with SimpleTES's ZNAA evaluator.

The candidate supplies the ``Placer`` of a fixed ZAC-style pipeline (scheduler, reuse analyzer, placer, router); the
evaluator compiles each benchmark circuit onto the zoned machine and scores it against a cached ZAC baseline as
``0.5 * (ln(base_time/time) + ln(base_neglog_fidelity/neglog_fidelity))``, averaged over circuits, with -1 for a
circuit that fails to compile.

Two circuit sets, because cost forces it. One evaluation over all 36 evolution circuits did not finish in two hours -
the 200-to-280-qubit circuits dominate - while the 19 circuits of at most 25 qubits cost about 250 s. The search
therefore runs on those 19, and ``--test`` runs the full 36-circuit ``benchmark_evaluation`` set that the published
comparison uses. Both are SimpleTES's own circuits and scorer; only which circuits are seen changes.

The reported quantity is the geometric mean execution time in microseconds over the scored set, which is what the
published table compares (ZAC 29187.7 us, SimpleTES 19507.5 us). It is derived from the baseline geometric mean and
the evaluator's mean log time ratio, both of which this runner reports so the derivation can be checked.

Usage: znaa.py <candidate.py> <out.json> [--test]
"""

import json
import math
import os
import sys
import traceback
from pathlib import Path

ROOT = os.environ.get("EVH_DISCOVERY_ROOT", "")
TASK = Path(ROOT) / "src" / "simpletes" / "datasets" / "znaa" / "znaa"
SEARCH_MAX_QUBIT = 25          # the 19 circuits that keep one evaluation near 250 s


def baseline_geomean(names: list[str]) -> float | None:
    path = TASK / ".evaluator_baseline.json"
    if not path.exists():
        return None
    base = json.loads(path.read_text())
    have = [base[n]["time_us"] for n in names if n in base]
    return math.exp(sum(math.log(t) for t in have) / len(have)) if have else None


def circuits(folder: Path, max_qubit: int | None) -> list[str]:
    out = []
    for f in sorted(folder.glob("*.znaa")):
        name = f.stem
        n = name.rsplit("_n", 1)[-1]
        if max_qubit is None or (n.isdigit() and int(n) <= max_qubit):
            out.append(name)
    return out


def fail(reason: str) -> dict:
    return {"score": -1.0, "valid": False, "diagnostics": {"valid": False, "error": reason[:400]}, "payload": None}


def main() -> None:
    cand, out = sys.argv[1], sys.argv[2]
    test = "--test" in sys.argv[3:]
    try:
        sys.path.insert(0, str(TASK))
        import evaluator as E

        folder = TASK / ("benchmark_evaluation" if test else "benchmark")
        max_qubit = None if test else SEARCH_MAX_QUBIT
        E._LIB_CIRCUITS = folder
        E.MAX_QUBIT = max_qubit if max_qubit is not None else 100000
        E.KEEP_PER_CIRCUIT_INFO = True
        names = circuits(folder, max_qubit)

        session = E.EvaluationSession(cand)
        r = session.run()
        score = float(r.get("combined_score", -1.0))
        ok = bool(r.get("ok"))

        # The public output keeps only the evaluator's best and worst three circuits, and its combined improvement is
        # weighted by ln(qubits). The published comparison is an UNWEIGHTED geometric mean of times, so take the
        # per-circuit log ratios the session still holds before pruning and combine them ourselves.
        full = getattr(session, "out", {}) or {}
        base = json.loads((TASK / ".evaluator_baseline.json").read_text())
        circuit_rows, ratios = [], []
        for name in names:
            imp = full.get(f"{name}_time_improvement")
            if imp is None or name not in base:
                continue
            try:
                imp = float(imp)
            except (TypeError, ValueError):
                continue
            ratios.append(imp)
            circuit_rows.append({"circuit": name, "score": full.get(f"{name}_score"),
                                 "time_improvement": imp,
                                 "fidelity_improvement": full.get(f"{name}_fidelity_improvement"),
                                 "baseline_time_us": base[name]["time_us"],
                                 "time_us": base[name]["time_us"] * math.exp(-imp)})
        base_g = baseline_geomean([row["circuit"] for row in circuit_rows]) if circuit_rows else None
        geomean_us = (base_g * math.exp(-sum(ratios) / len(ratios))) if (base_g and ratios) else None
        ratio = r.get("combined_time_improvement")

        diag = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
        diag.update({
            "valid": ok,
            "circuit_set": folder.name, "circuits_scored": len(names),
            "max_qubit": max_qubit,
            "baseline_geomean_time_us": round(base_g, 1) if base_g else None,
            "geomean_time_us": round(geomean_us, 1) if geomean_us else None,
            "note": "score is the evaluator's combined_score (higher is better); geomean_time_us is the reported "
                    "quantity (lower is better): the unweighted geometric mean execution time over the scored "
                    "circuits, which is what the published table compares",
            "circuits_with_times": len(circuit_rows),
            "weighted_mean_log_time_ratio": ratio,
            "best_circuits": r.get("highest_score_circuits"),
            "worst_circuits": r.get("lowest_score_circuits"),
            "component_total_times": r.get("component_total_times"),
            "error_type_counts": r.get("error_type_counts"),
        })
        payload = {"circuits": circuit_rows, "geomean_time_us": geomean_us,
                   "baseline_geomean_time_us": base_g, "circuit_set": folder.name, "score": score}
        json.dump({"score": score, "valid": ok, "diagnostics": diag, "payload": payload}, open(out, "w"),
                  default=str)
    except Exception as exc:
        json.dump(fail(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-600:]}"), open(out, "w"))


if __name__ == "__main__":
    main()
