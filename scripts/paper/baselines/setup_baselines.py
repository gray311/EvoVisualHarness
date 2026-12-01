#!/usr/bin/env python3
"""Fetch the pinned Table 4 baselines (scripts/paper/baselines/sources.json) into .deps/baselines/, apply their patches
and build each one's Python environment (<dest>/.venv) with this interpreter; fetch the pinned agent binaries (Claude
Code, OpenCode, Codex) into .deps/baselines/bin/.

    python3 scripts/paper/baselines/setup_baselines.py --all          # or: --only pyvision hermit claude
    python3 scripts/paper/baselines/setup_baselines.py --only hermit --no-venv

Run it with the Python the baselines will run under (Table 4: the python:3.12 container image), because a venv points
at its interpreter. A repository is cloned and checked out at its commit, an archive is downloaded and checked against
its sha256; an existing checkout at another commit is refused. Patches are applied once (recorded in
<dest>/.evh_patches), and a patch that no longer applies stops the setup. The installed versions are written to
<dest>/.venv/evh_freeze.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = json.loads((HERE / "sources.json").read_text())
DEPS = ROOT / ".deps" / "baselines"


def run(*cmd: str, cwd: Path | None = None) -> str:
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


ARCHIVES: dict[str, str] = {}          # dest -> a local copy of the archive (--archive), checked against the same sha256


def download(url: str) -> bytes:
    """Some archive hosts refuse a script's default user agent."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) evh-setup"})
    return urllib.request.urlopen(request, timeout=600).read()


def fetch(src: dict) -> Path:
    dest = DEPS / src["dest"]
    if "url" not in src and "archive" not in src:             # an environment only
        dest.mkdir(parents=True, exist_ok=True)
    elif "url" in src:
        if (dest / ".git").exists():
            head = run("git", "rev-parse", "HEAD", cwd=dest)
            if head != src["commit"]:
                raise SystemExit(f"{dest} is at {head[:7]}, not the pinned {src['commit'][:7]}; move it away and rerun")
            print(f"ok      {src['name']} @ {head[:7]}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"clone   {src['name']} {src['url']}")
            run("git", "clone", "--quiet", src["url"], str(dest))
            run("git", "checkout", "--quiet", src["commit"], cwd=dest)
    elif not (dest / ".evh_archive").exists():
        local = ARCHIVES.get(src["dest"])
        print(f"fetch   {src['name']} {local or src['archive']}")
        data = Path(local).read_bytes() if local else download(src["archive"])
        digest = hashlib.sha256(data).hexdigest()
        if digest != src["sha256"]:
            raise SystemExit(f"{src['name']}: the archive's sha256 is {digest}, not the pinned {src['sha256']}")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            top = {n.split("/", 1)[0] for n in names}
            strip = len(top) == 1 and all("/" in n for n in names)      # one top folder: unpack its contents
            for info in z.infolist():
                rel = info.filename.split("/", 1)[1] if strip else info.filename
                if not rel or info.is_dir():
                    continue
                if rel.startswith("/") or ".." in Path(rel).parts:
                    raise SystemExit(f"{src['name']}: the archive names a path outside its folder: {rel}")
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
        (dest / ".evh_archive").write_text(digest + "\n")
    else:
        print(f"ok      {src['name']} (archive {src['sha256'][:12]})")
    return dest


def patch(src: dict, dest: Path) -> None:
    """Apply the listed patches once each, and check that each one is in the files afterwards. An archive's folder is
    not a repository, but it lies inside this one, where ``git apply`` would take its paths from this repository's root
    and skip them all without an error: git is kept from looking above the folder."""
    done_file = dest / ".evh_patches"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    env = None if (dest / ".git").exists() else dict(os.environ, GIT_CEILING_DIRECTORIES=str(dest.parent))
    for rel in src.get("patches", []):
        p = HERE / rel
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in done:
            continue
        subprocess.run(["git", "apply", "--check", str(p)], cwd=dest, env=env, check=True)
        subprocess.run(["git", "apply", str(p)], cwd=dest, env=env, check=True)
        if subprocess.run(["git", "apply", "--check", "--reverse", str(p)], cwd=dest, env=env).returncode:
            raise SystemExit(f"{src['name']}: {rel} reported applied but is not in the files")
        done.add(digest)
        done_file.write_text("".join(d + "\n" for d in sorted(done)))
        print(f"patched {src['name']}: {rel}")


def venv(src: dict, dest: Path) -> None:
    env = dest / ".venv"
    if not (env / "bin" / "python").exists():
        run(sys.executable, "-m", "venv", str(env))
    py = str(env / "bin" / "python")
    run(py, "-m", "pip", "install", "--quiet", "--upgrade", "pip")
    print(f"install {src['name']}: pip install {' '.join(src['install'])}")
    subprocess.run([py, "-m", "pip", "install", "--quiet", *src["install"]], cwd=dest, check=True)
    (env / "evh_freeze.txt").write_text(run(py, "-m", "pip", "freeze") + "\n")


def tool(t: dict) -> None:
    """A native binary from a pinned release archive, into .deps/baselines/bin/<name>."""
    out = DEPS / "bin" / t["name"]
    stamp = out.with_suffix(".version")
    if out.exists() and stamp.exists() and stamp.read_text().strip() == t["version"]:
        print(f"ok      {t['name']} {t['version']}")
        return
    print(f"fetch   {t['name']} {t['url']}")
    data = download(t["url"])
    digest = hashlib.sha256(data).hexdigest()
    if t.get("sha256") and digest != t["sha256"]:
        raise SystemExit(f"{t['name']}: the archive's sha256 is {digest}, not the pinned {t['sha256']}")
    if not t.get("sha256"):
        print(f"        sha256 {digest} (not pinned yet: pin it in sources.json)")
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        member = max((m for m in tar.getmembers() if m.isfile() and Path(m.name).name == t["member"]),
                     key=lambda m: m.size, default=None)
        if member is None:
            raise SystemExit(f"{t['name']}: no file {t['member']} in the archive")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(tar.extractfile(member).read())
    out.chmod(0o755)
    stamp.write_text(t["version"] + "\n")
    print(f"        -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*", default=[], help="names (case-insensitive) or dest folders")
    ap.add_argument("--no-venv", action="store_true", help="fetch and patch only")
    ap.add_argument("--archive", action="append", default=[], metavar="DEST=PATH",
                    help="use a local copy of an archive (it must match the pinned sha256)")
    a = ap.parse_args()
    ARCHIVES.update(x.split("=", 1) for x in a.archive)
    wanted = {w.lower() for w in a.only}
    chosen = [s for s in SOURCES["repos"] if a.all or s["name"].lower() in wanted or s["dest"] in wanted]
    tools = [t for t in SOURCES["tools"] if a.all or t["name"] in wanted]
    if not chosen and not tools:
        ap.error("name the baselines or tools (--only ...) or --all")
    for src in chosen:
        dest = fetch(src)
        patch(src, dest)
        if not a.no_venv:
            venv(src, dest)
    for t in tools:
        tool(t)
    print(f"done: {', '.join(s['name'] for s in chosen + tools)} in {DEPS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
