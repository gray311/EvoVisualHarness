#!/usr/bin/env python3
"""Fetch the pinned external code and data that some task families need (config/dataset/sources.json) into .deps/.

    python3 scripts/setup/setup_dataset.py --babyvision      # VISTA + BabyVision (unpacks data/babyvision_data.zip)
    python3 scripts/setup/setup_dataset.py --discovery       # skydiscover (seed programs of cp26, heilbronn11)
    python3 scripts/setup/setup_dataset.py --all

FrameStream, GlyphStream and custom families need nothing from here. Each repository is cloned and checked out at its
pinned commit; an existing checkout at the right commit is left alone, one at another commit is refused (move it away or
point EVH_*_ROOT at it - the loaders check the BabyVision revision themselves).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = json.loads((ROOT / "config" / "dataset" / "sources.json").read_text())
GROUPS = {"babyvision": ("VISTA", "BabyVision"), "discovery": ("skydiscover",)}


def git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def fetch(repo: dict, deps: Path) -> None:
    dest = deps / repo["dest"]
    if (dest / ".git").exists():
        head = git("rev-parse", "HEAD", cwd=dest)
        if head != repo["commit"]:
            raise SystemExit(f"{dest} is at {head[:7]}, not the pinned {repo['commit'][:7]}; move it away and rerun")
        print(f"ok      {repo['name']} @ {head[:7]} ({dest})")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"clone   {repo['name']} {repo['url']} -> {dest}")
        git("clone", "--quiet", repo["url"], str(dest))
        git("checkout", "--quiet", repo["commit"], cwd=dest)
        print(f"pinned  {repo['name']} @ {repo['commit'][:7]}")
    if repo.get("unpack"):
        archive = dest / repo["unpack"]
        target = archive.with_suffix("")
        if not target.exists():
            print(f"unpack  {archive.relative_to(dest)}")
            with zipfile.ZipFile(archive) as z:
                z.extractall(archive.parent)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--babyvision", action="store_true")
    ap.add_argument("--discovery", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    groups = [g for g in GROUPS if a.all or getattr(a, g)]
    if not groups:
        ap.print_help()
        return 1
    deps = Path(os.environ.get("EVH_DEPS") or ROOT / ".deps")
    wanted = {name for g in groups for name in GROUPS[g]}
    for repo in SOURCES["repos"]:
        if repo["name"] in wanted:
            fetch(repo, deps)
    if "discovery" in groups:
        import importlib.util
        if importlib.util.find_spec("engibench") is None:
            print("note    the EngiBench problems (beams2d, photonics2d, thermoelastic2d) also need: pip install -e \".[discovery]\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
