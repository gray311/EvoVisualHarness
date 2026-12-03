"""Score one u-shaped scaling-law candidate, as SimpleTES's evaluator scores it.

SimpleTES's own evaluator re-downloads and re-filters the HuggingFace split on every call, which costs about two
minutes per evaluation and would dominate an evolution run. This runner reads the same rows from the .npz that
setup_discovery.py cached and reproduces the published metric exactly: fit per group on the train split, predict on the
scored split, pool every group's points, and report ``r2 = 1 - mean(MSE/Var)`` over the pooled set. verify.py checks
that against the upstream evaluator on the released best program, so the two cannot drift apart silently.

Two modes, and the difference matters:

``--test`` is the reported number and follows SimpleTES exactly - fit every group on all 389 train points, predict the
127 held-out points, pool them, report R^2. Only scripts/discovery/rescore.py runs it, so the search never sees it.

Without ``--test`` the runner scores an EXTRAPOLATION split of the train points: each group is cut at the 75th
percentile of log_flops, the program is fitted on the smaller models and scored on the larger ones. SimpleTES instead
searched on the train fit itself, which we measured to be a misleading signal - a program evolved against it reached
R^2 = 0.936 on train and -2.13 on the held-out points, because fitting 389 points says nothing about extrapolating
past them, which is the whole task. Scoring the search the same way the task is scored, one split further in, costs
no comparability: the reported number is still the upstream metric on the upstream split.

Usage: u_shape.py <candidate.py> <out.json> [--test]
"""

import importlib.util
import json
import os
import sys
import traceback

import numpy as np

MAX_PARAMS = 6  # the task statement's limit, enforced by the upstream evaluator
DATA = os.path.join(os.environ.get("EVH_DISCOVERY_ROOT", ""), "data", "u_shape", "data.npz")


def load(split: str) -> dict:
    with np.load(DATA) as z:
        keys = {k.split("|")[1] for k in z.files if k.startswith(f"{split}|")}
        return {g: (z[f"{split}|{g}|X"], z[f"{split}|{g}|y"]) for g in sorted(keys)}


def extrapolation_split(train: dict, quantile: float = 0.75, min_val: int = 3) -> tuple[dict, dict]:
    """Cut each group at a log_flops quantile: fit on the smaller models, score on the larger ones."""
    fit, val = {}, {}
    for g, (x, y) in train.items():
        cut = np.quantile(x[:, 0], quantile)
        upper = x[:, 0] > cut
        if int(upper.sum()) < min_val:          # a small group still has to hold back something to score
            order = np.argsort(x[:, 0])
            upper = np.zeros(len(x), bool)
            upper[order[-min_val:]] = True
        fit[g], val[g] = (x[~upper], y[~upper]), (x[upper], y[upper])
    return fit, val


def fail(reason: str) -> dict:
    return {"score": -1e6, "valid": False, "diagnostics": {"valid": False, "error": reason[:400]}, "payload": None}


def main() -> None:
    cand, out = sys.argv[1], sys.argv[2]
    split = "test" if "--test" in sys.argv[3:] else "train"
    try:
        spec = importlib.util.spec_from_file_location("candidate", cand)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        train = load("train")
        if split == "test":
            fitted, scored = train, load("test")
        else:
            fitted, scored = extrapolation_split(train)

        params, groups = {}, []
        for g, (x, y) in fitted.items():
            p = module.fit_scaling_law(x, y)
            if int(np.asarray(p).size) > MAX_PARAMS:
                raise ValueError(f"group {g}: {np.asarray(p).size} parameters, at most {MAX_PARAMS} are allowed")
            params[g] = p

        pred, true = [], []
        for g, (x, y) in scored.items():
            p = np.asarray(module.scaling_law_func(x, params[g]), dtype=float).reshape(-1)
            if p.shape != y.shape:
                raise ValueError(f"group {g}: predicted {p.shape}, expected {y.shape}")
            pred.append(p)
            true.append(y)
            order = np.argsort(x[:, 0])
            fx, fy = fitted[g]
            forder = np.argsort(fx[:, 0])
            curve = np.linspace(min(fx[:, 0].min(), x[:, 0].min()), max(fx[:, 0].max(), x[:, 0].max()), 120)
            drawn = np.asarray(module.scaling_law_func(curve.reshape(-1, 1), params[g]), dtype=float).reshape(-1)
            groups.append({"group": g, "log_flops": x[order, 0].tolist(),
                           "brier_score": y[order].tolist(), "predicted": p[order].tolist(),
                           "fit_log_flops": fx[forder, 0].tolist(), "fit_brier_score": fy[forder].tolist(),
                           "curve_log_flops": curve.tolist(), "curve_predicted": drawn.tolist()})

        pred, true = np.concatenate(pred), np.concatenate(true)
        if not np.all(np.isfinite(pred)):
            raise ValueError("predictions contain NaN or Inf")
        mse = float(np.mean((true - pred) ** 2))
        var = float(np.var(true))
        r2 = 1.0 - mse / var
        per_group = {g["group"]: round(1.0 - float(np.mean((np.array(g["brier_score"]) - np.array(g["predicted"])) ** 2)
                                                  / max(np.var(g["brier_score"]), 1e-12)), 4) for g in groups}
        name = "held-out test models" if split == "test" else "the largest models of each train group"
        diag = {"valid": True, "r2": round(r2, 6), "scored_on": name, "n_points": int(true.size),
                "n_fitted": int(sum(len(y) for _, y in fitted.values())),
                "nmse": round(mse / var, 6), "parameters_per_group": {g: int(np.asarray(p).size)
                                                                      for g, p in params.items()},
                "r2_per_group": per_group,
                "worst_groups": sorted(per_group, key=per_group.get)[:3]}
        json.dump({"score": r2, "valid": True, "diagnostics": diag, "payload": {"groups": groups, "r2": r2}},
                  open(out, "w"))
    except Exception as exc:
        json.dump(fail(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-600:]}"), open(out, "w"))


if __name__ == "__main__":
    main()
