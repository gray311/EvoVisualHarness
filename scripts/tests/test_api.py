"""The ``evovisualharness`` API: import, tasks, and one full ``optimize`` call - a task description and a train batch
in, an evolved harness package and the visual harness library out - with scripted models and no API."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

import evovisualharness as evh

ROOT = Path(__file__).resolve().parents[2]


def train_batch(n: int = 8) -> list:
    out = []
    for i in range(n):
        im = Image.new("RGB", (160, 100), (230, 230, 230))
        x = 20 if i % 2 else 120
        ImageDraw.Draw(im).ellipse([x, 30, x + 24, 54], fill=(200, 40, 40))
        out.append({"image": im, "question": "Is the red dot on the left or the right? Answer left or right.",
                    "answer": "left" if i % 2 else "right", "type": "side"})
    return out


class ImportTest(unittest.TestCase):
    def test_public_surface(self):
        for name in ("optimize", "run_harness", "load_task", "Task", "Result", "INITIAL_HARNESS",
                     "INITIAL_DISCOVERY_HARNESS", "examples"):
            self.assertTrue(hasattr(evh, name), name)
        self.assertTrue((evh.INITIAL_HARNESS / "agent.yaml").is_file())
        self.assertTrue((evh.INITIAL_HARNESS / "system.md").is_file())
        self.assertEqual(evh.ROOT, ROOT)

    def test_builtin_tasks(self):
        fs = evh.examples.framestream.init_task()
        self.assertEqual((fs.gate_split, fs.feedback_split, fs.test_split), ("fs_gate", "fs_feedback", "fs_test"))
        self.assertEqual(evh.load_task("glyphstream").name, "glyphstream")
        self.assertEqual(evh.load_task("cp26").family, "discovery")
        with self.assertRaises(ValueError):
            evh.load_task("no-such-task")


class OptimizeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="evh_api_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_dry_run_resolves_without_running(self):
        task = evh.Task.from_examples("sides", "Say on which side a dot is.", train_batch(), root=self.tmp / "task")
        r = evh.optimize(task, run_root=self.tmp / "runs", dry_run=True)
        self.assertEqual(r.rounds_completed, 0)
        self.assertEqual(r.run_dir, self.tmp / "runs" / "evh" / "sides")
        self.assertEqual(r.library_path, self.tmp / "runs" / "evh" / "library")

    def test_description_and_train_batch_in_harness_and_library_out(self):
        import dryrun_evolve
        dryrun_evolve.install_fakes()
        r = evh.optimize("sides", description="Say on which side a dot is.", train_batch=train_batch(),
                         run_root=self.tmp / "runs", rounds=1, proposals_per_round=3, preflight=False, parallel=2)
        self.assertEqual(r.rounds_completed, 1)
        self.assertTrue((r.best_harness_path / "agent.yaml").is_file())
        self.assertTrue(r.library_path.is_dir())
        self.assertIsInstance(r.library(), dict)
        state = r.state_path.read_text()
        self.assertIn('"archive"', state)


if __name__ == "__main__":
    unittest.main()
