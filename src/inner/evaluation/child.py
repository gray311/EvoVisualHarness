"""Run one candidate program in isolation: import it, call its entry function, save the result arrays.

Usage: python -I child.py <entry_fn> <candidate.py> <out.npz>
"""

import importlib.util
import sys

import numpy as np


def main() -> None:
    entry, cand_path, out_path = sys.argv[1:4]
    spec = importlib.util.spec_from_file_location("candidate", cand_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = getattr(module, entry)()
    items = result if isinstance(result, tuple | list) and not isinstance(result, np.ndarray) else (result,)
    np.savez(out_path, *[np.asarray(x, dtype=float) for x in items])


if __name__ == "__main__":
    main()
