"""Run the Blender tests inside Blender:

    blender -b --factory-startup --python tests/blender/run_tests.py -- [-v] [name filter]

or ``python tools/blender_tests.py [-v] [filter]`` which finds Blender for you.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    verbose = "-v" in argv
    pattern = next((a for a in argv if not a.startswith("-")), "")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for f in sorted(os.listdir(HERE)):
        if f.endswith("_tests.py"):
            suite.addTests(loader.loadTestsFromName(f[:-3]))

    def flat(s):
        for t in s:
            if isinstance(t, unittest.TestSuite):
                yield from flat(t)
            else:
                yield t

    if pattern:
        suite = unittest.TestSuite([t for t in flat(suite) if pattern in t.id()])
    res = unittest.TextTestRunner(verbosity=2 if verbose else 1).run(suite)
    sys.stdout.flush()
    os._exit(0 if res.wasSuccessful() else 1)


main()
