"""The runtime audit (scripts/tests/runtime_audit.py) as a test: every kind of harness part reaches the model where it
should - tools, skills, sub-agents, the five middleware hooks, visual memory, frame streams, the evidence twin - with
a scripted model and no dataset."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class RuntimeAuditTest(unittest.TestCase):
    def test_every_check_passes(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts/tests/runtime_audit.py")], capture_output=True, text=True,
                           timeout=900)
        fails = [line for line in r.stdout.splitlines() if line.startswith("FAIL")]
        self.assertEqual(r.returncode, 0, "\n".join(fails) or r.stderr[-2000:])
        self.assertRegex(r.stdout, r"(\d+)/\1 checks passed")


if __name__ == "__main__":
    unittest.main()
