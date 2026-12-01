"""The whole path a user's script takes, against a scripted local endpoint: ``evovisualharness.optimize`` from a script in
its own interpreter, rollouts in spawned processes, every call over HTTP through the key pool. Checks that the run
completes, that calls rotate over the keys and step past a refused one, and that a script without a main guard gets an
error that says how to fix it."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from fake_endpoint import FakeEndpoint

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = '''
import sys
from pathlib import Path
from PIL import Image, ImageDraw
import evovisualharness as evh


def batch():
    out = []
    for i in range(8):
        im = Image.new("RGB", (160, 100), (230, 230, 230))
        x = 20 if i % 2 else 120
        ImageDraw.Draw(im).ellipse([x, 30, x + 24, 54], fill=(200, 40, 40))
        out.append({"image": im, "question": "Is the red dot on the left or the right? Answer left or right.",
                    "answer": "left" if i % 2 else "right", "type": "side"})
    return out


def main():
    run = Path(sys.argv[1])
    r = evh.optimize("sides", description="Say on which side a dot is.", train_batch=batch(), run_root=run,
                     rounds=1, proposals_per_round=2, preflight=False, parallel=3)
    print("RESULT", r.rounds_completed, (r.best_harness_path / "agent.yaml").is_file(), flush=True)
    row = evh.run_harness(r.best_harness_path, evh.Task(name=r.task), split="gate", parallel=2)
    print("HELD", row["n_ok"], row["n"], flush=True)

'''


class EndpointPoolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="evh_endpoint_"))
        self.keyfile = self.tmp / "keys"
        self.keyfile.write_text("# test pool\nkey-a\nkey-b\nkey-bad\nkey-c\n")
        self.keyfile.chmod(0o600)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_script(self, endpoint: FakeEndpoint, guarded: bool) -> subprocess.CompletedProcess:
        script = self.tmp / ("guarded.py" if guarded else "unguarded.py")
        script.write_text(textwrap.dedent(SCRIPT) + ('if __name__ == "__main__":\n    main()\n' if guarded else "main()\n"))
        env = dict(os.environ, EVH_API_BASE=endpoint.url, EVH_API_KEY_FILE=str(self.keyfile),
                   EVH_EXECUTOR="fake-executor", EVH_PROPOSER="fake-proposer",
                   PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT / "scripts" / "tests")]))
        env.pop("EVH_API_KEY", None)
        return subprocess.run([sys.executable, str(script), str(self.tmp / "runs")], env=env, capture_output=True,
                              text=True, timeout=900, cwd=str(self.tmp))

    def test_a_script_runs_the_loop_over_the_key_pool(self):
        with FakeEndpoint(refused={"key-bad"}) as ep:
            r = self.run_script(ep, guarded=True)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertIn("RESULT 1 True", r.stdout)
        self.assertIn("HELD 4 4", r.stdout)
        good = {k for k in ep.keys if k != "key-bad"}
        self.assertGreaterEqual(len(good), 2, "calls did not rotate over the pool")
        self.assertLessEqual(good, {"key-a", "key-b", "key-c"})

    def test_a_script_without_a_main_guard_is_told_why(self):
        with FakeEndpoint() as ep:
            r = self.run_script(ep, guarded=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('if __name__ == "__main__"', r.stderr)


if __name__ == "__main__":
    unittest.main()
