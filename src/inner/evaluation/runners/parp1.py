"""Score one PARP1 candidate under the DOCKSTRING objective, as the Hyra-results pipeline scores it.

The candidate proposes molecules; the objective of each is ``Vina score + 10 * (1 - QED)``, lower is better, and the
reported number is the mean of the best three - the quantity Hyra-results reports as -10.60 against olaparib's -9.77.
This runner re-implements their ``solve.py`` docking path exactly (RDKit ETKDG at seed 42, MMFF optimisation, Meeko
PDBQT, AutoDock Vina with the stock DOCKSTRING PARP1 receptor, box centre and size, seed 42, exhaustiveness 8), since
Hyra released the pipeline inside their solver rather than as an evaluator. verify.py checks it against their released
25 molecules.

Docking one molecule costs 1-3 CPU-minutes, which an evolution run cannot pay per candidate: the same phthalazinone
scaffolds reappear across rollouts constantly. Docking here is deterministic (fixed seeds), so every result is cached
on disk under the molecule's canonical SMILES and shared by every rollout of every run. The cache changes no score;
it only stops us paying twice for the same molecule.

Scores are negated for EvoVisualHarness, which maximizes: ``score = -(mean of the three best objectives)``.

Usage: parp1.py <candidate.py> <out.json>
"""

import hashlib
import importlib.util
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

ROOT = os.environ.get("EVH_DISCOVERY_ROOT", "")
HYRA = os.path.join(ROOT, "src", "hyra", "AI4Science", "parp1_docking", "solution")
RECEPTOR = os.path.join(HYRA, "parp1_receptor.pdbqt")
CACHE = os.path.join(ROOT, "cache", "parp1")
BOX_CENTER = [26.835, 11.332, 27.744]
BOX_SIZE = [30.0, 30.0, 30.0]
SEED = 42
EXHAUSTIVENESS = 8
MAX_MOLECULES = 25            # Hyra-results submits 25; more would only buy a wider top-3 search
WORKERS = int(os.environ.get("EVH_PARP1_WORKERS", "4"))


def canonical(smiles: str):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    return (Chem.MolToSmiles(mol), mol) if mol is not None else (None, None)


def cached(smi: str) -> dict | None:
    path = os.path.join(CACHE, hashlib.sha1(smi.encode()).hexdigest() + ".json")
    if os.path.exists(path):
        try:
            return json.loads(open(path).read())
        except Exception:
            return None
    return None


def store(smi: str, rec: dict) -> None:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, hashlib.sha1(smi.encode()).hexdigest() + ".json")
    tmp = path + f".{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, path)                       # atomic: parallel rollouts share this cache


def dock(smi: str) -> dict:
    """Hyra's per-molecule pipeline. Returns {smiles, dock, qed, objective} or {smiles, error}."""
    hit = cached(smi)
    if hit is not None:
        return {**hit, "cached": True}
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from rdkit import Chem
    from rdkit.Chem import QED, AllChem
    from vina import Vina
    try:
        mol = Chem.MolFromSmiles(smi)
        molh = Chem.AddHs(mol)
        if AllChem.EmbedMolecule(molh, randomSeed=SEED) != 0:
            raise ValueError("no 3D conformer could be embedded")
        try:
            AllChem.MMFFOptimizeMolecule(molh)
        except Exception:
            pass                                 # Hyra tolerate a failed MMFF pass and dock the ETKDG pose
        setups = MoleculePreparation().prepare(molh)
        pdbqt, ok, _ = PDBQTWriterLegacy.write_string(setups[0])
        if not ok:
            raise ValueError("Meeko could not write a PDBQT")
        v = Vina(sf_name="vina", cpu=1, seed=SEED, verbosity=0)
        v.set_receptor(RECEPTOR)
        v.set_ligand_from_string(pdbqt)
        v.compute_vina_maps(center=BOX_CENTER, box_size=BOX_SIZE)
        v.dock(exhaustiveness=EXHAUSTIVENESS, n_poses=1)
        energy = float(v.energies(n_poses=1)[0][0])
        qed = float(QED.qed(mol))
        rec = {"smiles": smi, "dock": energy, "qed": qed, "objective": energy + 10.0 * (1.0 - qed)}
    except Exception as exc:
        rec = {"smiles": smi, "error": f"{type(exc).__name__}: {exc}"[:200]}
    store(smi, rec)
    return rec


def fail(reason: str) -> dict:
    return {"score": -1e6, "valid": False, "diagnostics": {"valid": False, "error": reason[:400]}, "payload": None}


def main() -> None:
    cand, out = sys.argv[1], sys.argv[2]
    try:
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
        spec = importlib.util.spec_from_file_location("candidate", cand)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        proposed = list(module.design_molecules())
        if not proposed:
            raise ValueError("design_molecules() returned nothing")

        seen, unique, rejected = set(), [], []
        for s in proposed:
            smi, mol = canonical(str(s))
            if smi is None:
                rejected.append({"smiles": str(s)[:120], "error": "RDKit could not parse this SMILES"})
            elif smi not in seen:
                seen.add(smi)
                unique.append(smi)
        over = len(unique) - MAX_MOLECULES
        unique = unique[:MAX_MOLECULES]
        with ProcessPoolExecutor(WORKERS) as pool:  # Vina holds the GIL while docking, so threads do not help
            results = list(pool.map(dock, unique))

        ok = sorted([r for r in results if "objective" in r], key=lambda r: r["objective"])
        failed = [r for r in results if "objective" not in r] + rejected
        if not ok:
            raise ValueError(f"no molecule could be docked ({len(failed)} failed)")
        top = ok[:3]
        top3 = sum(r["objective"] for r in top) / len(top)
        diag = {
            "valid": True,
            "top3_mean_objective": round(top3, 4),
            "note": "objective = Vina + 10*(1-QED), LOWER is better; the score is its negation",
            "proposed": len(proposed), "docked": len(ok), "failed": len(failed),
            "dropped_over_limit": max(over, 0),
            "best_molecules": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                                if k != "cached"} for r in ok[:8]],
            "failures": failed[:5],
            "cache_hits": sum(1 for r in results if r.get("cached")),
        }
        payload = {"molecules": [{"smiles": r["smiles"], "dock": r["dock"], "qed": r["qed"],
                                  "objective": r["objective"]} for r in ok], "top3_mean": top3}
        json.dump({"score": -top3, "valid": True, "diagnostics": diag, "payload": payload}, open(out, "w"))
    except Exception as exc:
        json.dump(fail(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-600:]}"), open(out, "w"))


if __name__ == "__main__":
    main()
