"""The model-swap workflow: hero import from a decompiled workspace, custom model import, swap, build steps."""
import os
import shutil
import subprocess
import tempfile
import unittest

import bpy

from source2_tools.bl import groups, hero_workflow as hw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRAVES = os.path.join(ROOT, "assets", "graves_original")


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def graves_workspace():
    """A temp workspace whose necro/decompiled folder is a junction to the Graves test assets."""
    ws = tempfile.mkdtemp(prefix="s2_ws_")
    os.makedirs(os.path.join(ws, "necro"))
    link = os.path.join(ws, "necro", "decompiled")
    subprocess.check_call(["cmd", "/c", "mklink", "/J", link, GRAVES], stdout=subprocess.DEVNULL)
    return ws


def remove_workspace(ws):
    link = os.path.join(ws, "necro", "decompiled")
    if os.path.isdir(link):
        os.rmdir(link)               # removes the junction only, never the assets behind it
    shutil.rmtree(ws, ignore_errors=True)


@unittest.skipUnless(os.path.isfile(os.path.join(GRAVES, "models", "heroes_wip", "necro", "necro.vmdl")),
                     "Graves assets missing")
class HeroImportTests(unittest.TestCase):
    def setUp(self):
        reset()
        self.ws = graves_workspace()

    def tearDown(self):
        remove_workspace(self.ws)

    def test_import_hero_from_cached_workspace(self):
        msgs = []
        res = hw.import_hero("hero_necro", self.ws, log=msgs.append)
        self.assertTrue(res["cached"])
        col = res["group"]
        self.assertEqual(col.name, "necro_hero")
        self.assertEqual(groups.kind_of(col), "hero")
        info = hw.hero_info(col)
        self.assertEqual(info["codename"], "necro")
        self.assertEqual(info["vmdl_rel"], "models/heroes_wip/necro/necro.vmdl")
        arms = [o for o in col.all_objects if o.type == "ARMATURE"]
        self.assertEqual(len(arms), 1, "every mesh file shares one armature")
        self.assertGreater(len(arms[0].data.bones), 100)
        self.assertTrue(res["meshes"])
        for m in res["meshes"]:
            self.assertTrue(m.name.startswith("necro"))
            self.assertTrue(m.get(hw.ATTR_MESH))
            self.assertIs(groups.mesh_armature(m), arms[0])
        self.assertTrue(any("missing mesh file" in t for t in msgs) or len(res["meshes"]) >= 3)
        again = hw.import_hero("necro", self.ws)                    # already there: reused, not duplicated
        self.assertIs(again["group"], col)
        self.assertEqual(len([c for c in bpy.data.collections if groups.kind_of(c) == "hero"]), 1)

    def test_list_hero_meshes_marks_weapons(self):
        rows = hw.list_hero_meshes("necro", self.ws)
        names = {n: keep for n, _f, keep in rows}
        self.assertIn("necro", names)
        self.assertTrue(names["necro"])
        weapons = [n for n in names if "weapon" in n]
        self.assertTrue(weapons)
        self.assertFalse(any(names[n] for n in weapons))

    def test_available_heroes_fall_back_to_workspace(self):
        heroes = hw.list_available_heroes(self.ws, deadlock_root="Z:\\no_deadlock_here")
        self.assertIn(("necro", "necro"), heroes)
