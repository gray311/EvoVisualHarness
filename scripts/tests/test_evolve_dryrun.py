"""One full round of the loop with scripted models and no API: brainstorm, MMR / exploit / lineage picks, proposals,
validation, the code audit, rollouts, the targeted gate with confirmation passes, the crossover, the archive, structure
cards. The synthetic custom family always runs; FrameStream and GlyphStream run with EVH_SLOW_TESTS=1 (minutes each);
BabyVision runs when its pinned dataset is set up."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

import dryrun_evolve


class DryRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="evh_dry_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def check(self, task: str):
        state = dryrun_evolve.dry_run(task, self.tmp)
        self.assertEqual(state["round"], 1)
        self.assertGreater(state["executor_rollouts"], len(state["incumbent_rollouts"]))   # seed + candidates
        archive = state.get("archive", [])
        self.assertGreaterEqual(len(archive), 3)
        for entry in archive:
            self.assertIn("types", entry)
            self.assertIn("usage", entry)
        self.assertTrue(list((self.tmp / "run").glob("r1_*/STRUCTURE.md")))

    def test_custom_family(self):
        self.check("custom")

    @unittest.skipUnless(os.environ.get("EVH_SLOW_TESTS") == "1", "set EVH_SLOW_TESTS=1 for the synthetic stream families")
    def test_framestream(self):
        self.check("framestream")

    @unittest.skipUnless(os.environ.get("EVH_SLOW_TESTS") == "1", "set EVH_SLOW_TESTS=1 for the synthetic stream families")
    def test_glyphstream(self):
        self.check("glyphstream")

    def test_babyvision(self):
        try:
            from inner.tasks import babyvision
            babyvision.dataset()
        except Exception as exc:               # the pinned VISTA / BabyVision checkouts are not set up
            self.skipTest(f"BabyVision dataset not available: {type(exc).__name__}")
        self.check("babyvision")


if __name__ == "__main__":
    unittest.main()
