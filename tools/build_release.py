"""Build the Blender extension zip (and optionally publish it as a GitHub release).

    python tools/build_release.py [--no-s2v] [--publish] [--notes "..."]

Output: dist/Source2Tools_Blender_v<version>.zip, a Blender extension (Edit > Preferences > Get Extensions >
Install from Disk).  Source2Viewer-CLI (MIT) from tools/Source2Viewer-CLI is bundled in source2_tools/bin.
--publish uploads it as GitHub release v<version> (needs the gh CLI, logged in); installed copies find it through
their update check.  Bump the version in source2_tools/core/__init__.py AND blender_manifest.toml first.
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
EXT = os.path.join(REPO, "source2_tools")
S2V = os.path.join(REPO, "tools", "Source2Viewer-CLI")
sys.path.insert(0, REPO)
from source2_tools.core.pipeline.updater import GITHUB_REPO  # noqa: E402
from blender_tests import blender  # noqa: E402


def versions():
    core = re.search(r'__version__\s*=\s*"([^"]+)"',
                     open(os.path.join(EXT, "core", "__init__.py"), encoding="utf-8").read()).group(1)
    man = re.search(r'^version\s*=\s*"([^"]+)"', open(os.path.join(EXT, "blender_manifest.toml"),
                                                       encoding="utf-8").read(), re.M).group(1)
    return core, man


def bundle_s2v(skip):
    dst = os.path.join(EXT, "bin")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    if skip:
        return
    exe = os.path.join(S2V, "Source2Viewer-CLI.exe")
    if not os.path.isfile(exe):
        sys.exit("Source2Viewer-CLI.exe not found in %s (or pass --no-s2v)" % S2V)
    os.makedirs(dst)
    for f in os.listdir(S2V):
        if f.lower().endswith((".exe", ".dll", ".txt")):
            shutil.copy2(os.path.join(S2V, f), os.path.join(dst, f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-s2v", action="store_true", help="don't bundle Source2Viewer-CLI")
    ap.add_argument("--publish", action="store_true", help="create GitHub release v<version> with the zip")
    ap.add_argument("--notes", default="", help="release notes (markdown) for --publish; default: generated")
    a = ap.parse_args()
    core, man = versions()
    if core != man:
        sys.exit("version mismatch: core/__init__.py says %s, blender_manifest.toml says %s" % (core, man))
    for d in [os.path.join(dp, x) for dp, ds, _f in os.walk(EXT) for x in ds if x == "__pycache__"]:
        shutil.rmtree(d, ignore_errors=True)
    bundle_s2v(a.no_s2v)
    os.makedirs(os.path.join(REPO, "dist"), exist_ok=True)
    out = os.path.join(REPO, "dist", "Source2Tools_Blender_v%s.zip" % core)
    if os.path.isfile(out):
        os.remove(out)
    bl = blender()
    subprocess.run([bl, "--factory-startup", "--command", "extension", "validate", EXT], check=True)
    subprocess.run([bl, "--factory-startup", "--command", "extension", "build", "--source-dir", EXT,
                    "--output-filepath", out], check=True)
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print("built %s (%.1f MB) sha256 %s" % (out, os.path.getsize(out) / 1e6, h))
    if a.publish:
        publish(core, out, a.notes)


def publish(ver, zip_path, notes=""):
    tag = "v" + ver
    if subprocess.run(["gh", "release", "view", tag, "--repo", GITHUB_REPO], capture_output=True).returncode == 0:
        sys.exit("release %s already exists on %s; bump the version first" % (tag, GITHUB_REPO))
    cmd = ["gh", "release", "create", tag, zip_path, "--repo", GITHUB_REPO, "--title", "Source2 Tools for Blender " + ver]
    cmd += ["--notes", notes] if notes else ["--generate-notes"]
    subprocess.run(cmd, check=True)
    print("published %s on %s" % (tag, GITHUB_REPO))


if __name__ == "__main__":
    main()
