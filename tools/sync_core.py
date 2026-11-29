"""Copy the DCC-neutral core (formats, pipeline, fitting, scene, ...) from the Maya repo into this add-on.

    python tools/sync_core.py [path/to/deadlock_maya]

The core is plain Python shared by both plug-ins.  It is copied, not linked, so each repo releases on its own.
Blender-specific constants are patched on the way in (each patch must apply, so drift is caught).  Never edit
``source2_tools/core`` by hand: fix it in the Maya repo and sync.
"""
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DST = os.path.join(REPO, "source2_tools", "core")
TESTS = os.path.join(REPO, "tests")
DEFAULT_SRC = os.path.join(os.path.dirname(os.path.dirname(REPO)), "deadlock_maya")

CORE = ["scene.py", "fitting.py", "bonemap_guess.py", "formats", "pipeline", "data"]
SKIP = {"__pycache__"}
PURE_TESTS = ["test_anim.py", "test_bonemap_guess.py", "test_dmx.py", "test_fitting.py", "test_pipeline.py",
              "test_source1.py", "test_texcheck.py"]

# (file relative to core, old, new): every one must match exactly once
PATCHES = [
    ("pipeline/paths.py",
     '# <module root>/scripts/source2_tools/pipeline/paths.py -> module root is 3 levels up\n'
     'MODULE_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))',
     '# <add-on root>/core/pipeline/paths.py -> add-on root is 2 levels up\n'
     'MODULE_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))'),
    ("pipeline/paths.py", 'DEFAULT_ADDON = "dlmaya_work"', 'DEFAULT_ADDON = "dlblend_work"'),
    ("pipeline/paths.py", 'return os.path.join(base, "source2_tools", "settings.json")',
     'return os.path.join(base, "source2_tools_blender", "settings.json")'),
    ("pipeline/compile.py", 'ADDON_PREFIX = "dlmaya_"', 'ADDON_PREFIX = "dlblend_"'),
    ("pipeline/compile.py", 'addon: str = "dlmaya_work"', 'addon: str = "dlblend_work"'),
    ("pipeline/updater.py", 'GITHUB_REPO = "sxrmss/MayaSource2Tools"', 'GITHUB_REPO = "sxrmss/deadlock_blender"'),
    ("pipeline/updater.py", r'ASSET_RE = re.compile(r"^Source2Tools_Maya_v[\w.\-]+\.zip$", re.I)',
     r'ASSET_RE = re.compile(r"^Source2Tools_Blender_v[\w.\-]+\.zip$", re.I)'),
    ("pipeline/updater.py", 'USER_AGENT = "Source2Tools-Maya-updater"', 'USER_AGENT = "Source2Tools-Blender-updater"'),
]
# text replaced everywhere in the copied core (docs mention the Maya layer)
WORDING = [("dlmaya_", "dlblend_")]


def _copy(src_pkg):
    if os.path.isdir(DST):
        for name in os.listdir(DST):
            if name == "__init__.py":
                continue
            p = os.path.join(DST, name)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    os.makedirs(DST, exist_ok=True)
    for item in CORE:
        s = os.path.join(src_pkg, item)
        d = os.path.join(DST, item)
        if os.path.isdir(s):
            shutil.copytree(s, d, ignore=shutil.ignore_patterns(*SKIP, "*.pyc"))
        else:
            shutil.copy2(s, d)


def _patch():
    for rel, old, new in PATCHES:
        p = os.path.join(DST, *rel.split("/"))
        txt = open(p, encoding="utf-8").read()
        if txt.count(old) != 1:
            sys.exit("patch no longer applies to %s:\n  %s" % (rel, old.splitlines()[0]))
        open(p, "w", encoding="utf-8", newline="\n").write(txt.replace(old, new))
    for dirpath, _dirs, files in os.walk(DST):
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(dirpath, f)
                txt = open(p, encoding="utf-8").read()
                out = txt
                for a, b in WORDING:
                    out = out.replace(a, b)
                if out != txt:
                    open(p, "w", encoding="utf-8", newline="\n").write(out)


def _tests(src_tests):
    for name in PURE_TESTS:
        txt = open(os.path.join(src_tests, name), encoding="utf-8").read()
        txt = re.sub(r"\bsource2_tools\.(?!core\b)", "source2_tools.core.", txt)
        txt = re.sub(r"from source2_tools import ", "from source2_tools.core import ", txt)
        txt = txt.replace('"source2_tools", "scripts", "source2_tools"', '"source2_tools", "core"')
        for a, b in WORDING:
            txt = txt.replace(a, b)
        if name == "test_pipeline.py":     # Maya-only check (scans the Maya plug-in for an API class)
            txt = re.sub(r"\n\n\ndef test_no_api_classes_missing_from_maya_2023\(\):.*\Z", "\n", txt, flags=re.S)
        open(os.path.join(TESTS, name), "w", encoding="utf-8", newline="\n").write(txt)


def main():
    src_repo = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SRC
    src_pkg = os.path.join(src_repo, "source2_tools", "scripts", "source2_tools")
    if not os.path.isfile(os.path.join(src_pkg, "scene.py")):
        sys.exit("Maya repo not found at %s (pass its path)" % src_repo)
    _copy(src_pkg)
    _patch()
    _tests(os.path.join(src_repo, "tests"))
    print("core synced from %s" % src_repo)


if __name__ == "__main__":
    main()
