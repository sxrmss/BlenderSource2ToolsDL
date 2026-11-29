"""Run tests/blender/*_tests.py inside Blender (background, factory settings).

    python tools/blender_tests.py [-v] [name filter]       # S2_BLENDER=path\to\blender.exe to pick one
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CANDIDATES = [
    os.environ.get("S2_BLENDER", ""),
    r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
]


def blender():
    for c in CANDIDATES:
        if c and os.path.isfile(c):
            return c
    sys.exit("Blender not found: set S2_BLENDER")


if __name__ == "__main__":
    cmd = [blender(), "-b", "--factory-startup", "--python-exit-code", "1",
           "--python", os.path.join(REPO, "tests", "blender", "run_tests.py"), "--"] + sys.argv[1:]
    sys.exit(subprocess.call(cmd, cwd=REPO))
