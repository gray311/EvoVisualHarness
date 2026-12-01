"""Contract tests for EvoVisualHarness: put <root>/src and the tests on sys.path, and isolate the run from any site
configuration (scripted models, no API key, no network)."""
import os
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
TESTS = Path(__file__).resolve().parent
for path in (SRC, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

os.environ["EVH_EXECUTOR"] = "fake-executor"
os.environ["EVH_PROPOSER"] = "fake-proposer"
os.environ["EVH_API_KEY"] = "test-key-unused"
os.environ.pop("EVH_API_KEY_FILE", None)
os.environ.setdefault("EVH_GATE_UNIT", "question")
os.environ.setdefault("EVH_TWIN_MODE", "swap")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "evh_mpl"))
