"""Task families: the synthetic families generate every scene of every split, and a family built from a description
and a train batch splits, scores, streams and swaps as the loop expects."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from inner.tasks import custom, registry


class SyntheticFamilyTest(unittest.TestCase):
    def test_framestream_and_glyphstream_scenes_exist_for_every_split(self):
        for name in ("framestream", "glyphstream"):
            mod = registry.module(name)
            for split in mod.SPLITS:
                ids = mod.split(split)
                self.assertTrue(ids, (name, split))
                t = registry.make(name, ids[0])
                self.assertEqual(len(t.frames()), 8)
                self.assertTrue(t.text.strip())
            seen = [set(mod.split(s)) for s in mod.SPLITS]
            for i, a in enumerate(seen):
                for b in seen[i + 1:]:
                    self.assertFalse(a & b, f"{name}: overlapping splits")

    def test_glyphstream_caps_memory_by_pixels(self):
        t = registry.make("glyphstream", registry.module("glyphstream").split("gs_gate")[0])
        self.assertIsNone(t.memory_images)
        self.assertEqual(t.memory_pixels, t.image().size[0] * t.image().size[1])


class CustomFamilyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="evh_custom_"))
        pics = [Image.new("RGB", (64, 48), (20 * i, 100, 200)) for i in range(10)]
        examples = [{"question": f"q{i}", "answer": "A" if i % 2 else "B", "image": pics[i], "type": "x" if i < 6 else "y"}
                    for i in range(8)]
        examples += [{"question": "q8", "answer": "A", "image": pics[8], "split": "test"},
                     {"question": "stream", "answer": "3", "frames": [pics[0], pics[1], pics[9]], "type": "s"}]
        self.name = custom.write_family(self.tmp / "fam", name="unit", description="facts about the task",
                                        examples=examples)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_splits(self):
        fam = registry.module(self.name)
        train, feedback, gate, test = (set(fam.split(s)) for s in ("train", "feedback", "gate", "test"))
        self.assertEqual(feedback | gate, train)
        self.assertFalse(feedback & gate)
        self.assertEqual(test, {8})
        self.assertFalse(test & train)
        self.assertEqual(fam.PROPOSER_NOTE, "facts about the task")
        self.assertEqual(fam.seeds_for("gate", 2)[-1] // custom.PASS_STRIDE, 1)

    def test_scoring_and_extraction(self):
        t = registry.make(self.name, 0)
        self.assertEqual(t.extract("so \\boxed{ b }"), "b")
        self.assertTrue(t.exact("b"))
        self.assertFalse(t.exact("A"))
        self.assertEqual(t.judge("B"), {"judged": True, "llm_judge_result": True})
        self.assertNotIn("B", t.text.split("\n")[0])        # the reference never reaches the executor

    def test_stream_example_and_swap(self):
        t = registry.make(self.name, 9)
        self.assertEqual(len(t.frames()), 3)
        self.assertIn("LAST frame (3)", t.text)
        other = registry.make(self.name, 1).swap()
        self.assertNotEqual(other.task_id, 1)
        self.assertEqual(other.subtype, "x")


if __name__ == "__main__":
    unittest.main()
