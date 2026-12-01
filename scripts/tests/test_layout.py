"""EvoVisualHarness tree contract: self-contained sources, no credentials, pinned external code, configurations that load."""
from __future__ import annotations

import json
import re
import subprocess
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SECRET = re.compile(r"(sk-[A-Za-z0-9]{16,}|olp_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|Bearer [A-Za-z0-9_-]{20,})")


def tracked_text_files():
    for base in (ROOT / "src", ROOT / "scripts", ROOT / "config", ROOT / "examples", ROOT / "docs"):
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in (".py", ".sh", ".yaml", ".yml", ".json", ".md", ".example", ".txt"):
                yield path


class SelfContainedSourceTest(unittest.TestCase):
    def test_no_site_paths_in_src(self):
        for path in SRC.rglob("*.py"):
            text = path.read_text()
            self.assertNotIn("/lustre/", text, path)
            self.assertNotIn("/home/", text, path)

    def test_no_credentials_anywhere(self):
        for path in list(tracked_text_files()) + [ROOT / "README.md"]:
            self.assertIsNone(SECRET.search(path.read_text(errors="ignore")), path)

    def test_the_key_is_never_scraped_from_a_file_in_the_tree(self):
        llm = (SRC / "inner/runtime/llm.py").read_text()
        self.assertIn("EVH_API_KEY_FILE", llm)
        self.assertNotIn("inference.py", llm)


class LockTest(unittest.TestCase):
    def test_lock_pins_the_same_external_commits_as_the_sources(self):
        lock = json.loads((ROOT / "config/dependencies.lock.json").read_text())
        src = json.loads((ROOT / "config/dataset/sources.json").read_text())
        self.assertEqual({k: v["commit"] for k, v in lock["external"].items()}, {r["name"]: r["commit"] for r in src["repos"]})

    def test_config_hashes_match_the_lock(self):
        import hashlib
        lock = json.loads((ROOT / "config/dependencies.lock.json").read_text())
        for name, digest in lock["config"].items():
            self.assertEqual(hashlib.sha256((ROOT / "config" / name).read_bytes()).hexdigest(), digest, name)


class ConfigTest(unittest.TestCase):
    def test_config_files_exist(self):
        for name in ("pipeline.yaml", "visual_taxonomy.json", "env.sh", "local.env.example", "dataset/sources.json"):
            self.assertTrue((ROOT / "config" / name).is_file(), name)

    def test_the_taxonomy_is_the_papers(self):
        t = json.loads((ROOT / "config/visual_taxonomy.json").read_text())
        self.assertEqual(len(t["operations"]), 42)
        self.assertEqual(len({o["family"] for o in t["operations"]}), 8)
        self.assertEqual(len(t["principles"]), 8)
        self.assertEqual(len(t["property_to_operation"]), 13)
        self.assertEqual(len(t["negative_evidence"]), 26)

    def test_external_code_is_pinned_to_commits(self):
        src = json.loads((ROOT / "config/dataset/sources.json").read_text())
        self.assertTrue(src["repos"])
        for repo in src["repos"]:
            self.assertRegex(repo["commit"], r"^[0-9a-f]{40}$", repo["name"])
            self.assertTrue(repo["url"].startswith("https://"), repo["name"])

    def test_every_pipeline_config_loads(self):
        import pipeline
        keys = {f for f in pipeline.Config.__dataclass_fields__}
        for path in sorted((ROOT / "config/pipelines").glob("*.yaml")):
            data = yaml.safe_load(path.read_text()) or {}
            self.assertLessEqual(set(data), keys, path.name)
            cfg = pipeline.Config.load(str(path))
            self.assertTrue(cfg.task, path.name)

    def test_shell_scripts_parse(self):
        for path in [ROOT / "config/env.sh", *(ROOT / "scripts").rglob("*.sh")]:
            r = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{path}: {r.stderr}")


class HarnessPackageTest(unittest.TestCase):
    def test_initial_harnesses_load(self):
        from inner.runtime.runner import load_harness
        for rel in ("src/inner/harness", "src/inner/harness_discovery"):
            h = load_harness(ROOT / rel)
            self.assertTrue(h.system.strip(), rel)

    def test_initial_harnesses_have_no_spec_drift(self):
        from outer.proposing.propose import spec_drift
        for rel in ("src/inner/harness", "src/inner/harness_discovery", "src/inner/baselines/vista_qa",
                    "src/inner/baselines/vista_discovery"):
            self.assertEqual(spec_drift(ROOT / rel), [], rel)


if __name__ == "__main__":
    unittest.main()
