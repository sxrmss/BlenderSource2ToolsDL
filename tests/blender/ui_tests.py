"""The add-on as a user drives it: register, then the sidebar operators in workflow order.

Settings are redirected to a temp APPDATA so the real settings file is never touched.  The full Build (Valve's
compiler, minutes) only runs with S2_SLOW=1 and Deadlock + CS2 installed.
"""
import os
import shutil
import tempfile
import unittest

import bpy

import source2_tools
from source2_tools.bl import groups
from source2_tools.ui import state

from workflow_tests import GRAVES, graves_workspace, remove_workspace

NECRO = os.path.join(GRAVES, "models", "heroes_wip", "necro")


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.appdata = tempfile.mkdtemp(prefix="s2_appdata_")
        cls.old_appdata = os.environ.get("APPDATA")
        os.environ["APPDATA"] = cls.appdata
        os.environ["S2_NO_UPDATE_CHECK"] = "1"
        state.settings(reload=True)

    @classmethod
    def tearDownClass(cls):
        if cls.old_appdata is not None:
            os.environ["APPDATA"] = cls.old_appdata
        state.settings(reload=True)
        shutil.rmtree(cls.appdata, ignore_errors=True)

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        source2_tools.register()

    def tearDown(self):
        source2_tools.unregister()


class RegisterTests(_Base):
    def test_everything_registers_and_draws(self):
        from source2_tools.ui import ops_anim, ops_check, ops_main, ops_rig, panels
        for m in (ops_main, ops_rig, ops_check, ops_anim):
            for c in m.CLASSES:
                self.assertTrue(hasattr(bpy.types, c.__name__), c.__name__)
        p = bpy.context.scene.source2
        self.assertTrue(p.import_fit and p.keep_physics and p.keep_shape)
        self.assertFalse(p.match_proportions or p.loose_hands)
        self.assertEqual(p.bind_method, "retarget")
        self.assertIn("SOURCE2_PT_build", dir(bpy.types))
        self.assertEqual(len(panels.CLASSES), 17)

    def test_settings_fields_write_the_settings_file(self):
        p = bpy.context.scene.source2
        p.workspace = self.appdata
        self.assertEqual(state.settings(reload=True).get("workspace"), self.appdata)
        self.assertTrue(os.path.isfile(os.path.join(self.appdata, "source2_tools_blender", "settings.json")))
        p.update_check = False
        self.assertFalse(state.settings(reload=True).get("update_check"))

    def test_buttons_explain_what_is_missing(self):
        res = bpy.ops.source2.fit()
        self.assertEqual(res, {"CANCELLED"})                    # no hero: a warning, not a crash
        self.assertEqual(bpy.ops.source2.bind(), {"CANCELLED"})
        self.assertEqual(bpy.ops.source2.build(), {"CANCELLED"})

    def test_shader_preview_button_opens_image(self):
        bpy.ops.mesh.primitive_cube_add()
        bpy.context.object.data.materials.append(bpy.data.materials.new("Skin"))
        area = next(a for a in bpy.context.screen.areas if a.type == "VIEW_3D")
        with bpy.context.temp_override(area=area):
            self.assertEqual(bpy.ops.source2.shader_preview(), {"FINISHED"})
        self.assertEqual(area.type, "IMAGE_EDITOR")
        self.assertTrue(area.spaces.active.image.packed_file)

    def test_material_panel_settings(self):
        mat = bpy.data.materials.new("m")
        mp = mat.source2
        self.assertEqual(mp.transparency, "AUTO")
        mp.transparency = "ON"
        self.assertTrue(mat.get("s2_alpha_test"))
        mp.transparency = "AUTO"
        self.assertNotIn("s2_alpha_test", mat)
        mp.roughness = 0.3
        self.assertAlmostEqual(mat["s2_roughness"], 0.3, places=5)
        mp.double_sided = True
        self.assertTrue(mat["s2_double_sided"])

    def test_updater_never_installs_over_a_checkout(self):
        from source2_tools.ui import update
        self.assertFalse(update.can_install())
        update.STATE["release"] = {"version": "9.9.9", "asset_url": "x", "asset_name": "x.zip"}
        try:
            self.assertEqual(bpy.ops.source2.update_install(), {"CANCELLED"})
        finally:
            update.STATE["release"] = None


@unittest.skipUnless(os.path.isfile(os.path.join(NECRO, "necro.vmdl")), "Graves assets missing")
class WorkflowUITests(_Base):
    def setUp(self):
        super().setUp()
        self.ws = graves_workspace()
        bpy.context.scene.source2.workspace = self.ws

    def tearDown(self):
        super().tearDown()
        remove_workspace(self.ws)

    def test_hero_model_fit_bind_validate(self):
        p = bpy.context.scene.source2
        self.assertEqual(bpy.ops.source2.import_hero(code="necro"), {"FINISHED"})
        hero = groups.find_group("hero")
        self.assertIsNotNone(hero)
        # the hero's own head mesh stands in for "your model": same bone names as the hero
        self.assertEqual(bpy.ops.source2.import_model(filepath=os.path.join(NECRO, "necro_head3.dmx")),
                         {"FINISHED"})
        cust = groups.find_group("custom")
        self.assertIsNotNone(cust)
        self.assertEqual(p.mod_name, "necro_head3")
        self.assertEqual(bpy.ops.source2.fit(), {"FINISHED"})
        fit = state.fit()
        self.assertEqual(len(fit.data.bones), len(groups.armature_of(hero).data.bones))
        self.assertEqual(bpy.ops.source2.bind(), {"FINISHED"})
        sw = groups.find_group("swap")
        self.assertIsNotNone(sw)
        self.assertTrue(groups.meshes_of(sw))
        for m in groups.meshes_of(sw):
            self.assertIs(groups.mesh_armature(m), fit)
        self.assertEqual(bpy.ops.source2.validate(), {"FINISHED"})
        errors = [i.message for i in p.issues if i.severity == "error"]
        self.assertEqual(errors, [])
        self.assertEqual(bpy.ops.source2.refresh_build(), {"FINISHED"})
        rows = {r.mesh: r.replace for r in p.mesh_rows}
        self.assertTrue(rows.get("necro"))
        self.assertFalse(any(v for k, v in rows.items() if "weapon" in k))
        self.assertEqual(bpy.ops.source2.bind_pose(), {"FINISHED"})
        self.assertEqual(bpy.ops.source2.xray(), {"FINISHED"})
        self.assertEqual(bpy.ops.source2.helpers(), {"FINISHED"})

    def test_clip_list_from_the_workspace(self):
        bpy.ops.source2.import_hero(code="necro")
        res = bpy.ops.source2.refresh_clips()
        p = bpy.context.scene.source2
        if res == {"FINISHED"}:
            self.assertGreater(len(p.clips), 0)

    def test_unplayable_clip_leaves_the_list(self):
        from source2_tools.bl import anim
        from source2_tools.core.pipeline.anim_export import UnplayableClip
        bpy.ops.source2.import_hero(code="necro")
        p = bpy.context.scene.source2
        for n in ("idle", "shoot_idle", "run_n"):
            p.clips.add().clip = n
        p.clip_index = 1

        def fail(*_a, **_k):
            raise UnplayableClip("Clip shoot_idle can't be previewed.")
        real, anim.load_and_apply = anim.load_and_apply, fail
        try:
            self.assertEqual(bpy.ops.source2.play_clip(play=False), {"CANCELLED"})
        finally:
            anim.load_and_apply = real
        self.assertEqual([c.clip for c in p.clips], ["idle", "run_n"])
        self.assertEqual(p.clip_index, 1)

    def test_import_compiled_model_from_a_mod(self):
        from source2_tools.core.formats import vpk
        from source2_tools.core.pipeline import paths
        dl, s2v = paths.find_deadlock(), paths.find_source2viewer()
        if not dl or not s2v:
            self.skipTest("Deadlock / Source2Viewer not found")
        p = bpy.context.scene.source2
        p.deadlock_root = dl
        bpy.ops.source2.import_hero(code="necro")
        mod = os.path.join(self.ws, "pak09_dir.vpk")
        rel = "models/heroes_wip/necro/necro.vmdl_c"
        vpk.write_vpk(mod, {rel: vpk.VpkReader(paths.deadlock_pak01(dl)).read(rel)})
        self.assertEqual(bpy.ops.source2.import_model(filepath=mod), {"FINISHED"})
        cust = groups.find_group("custom")
        self.assertIsNotNone(cust)
        self.assertEqual(p.mod_name, "necro")
        meshes = groups.meshes_of(cust)
        self.assertTrue(meshes)
        self.assertTrue(any(n.type == "TEX_IMAGE" and n.image for m in meshes for s in m.material_slots
                            if s.material and s.material.node_tree for n in s.material.node_tree.nodes))
        self.assertEqual(bpy.ops.source2.fit(), {"FINISHED"})

    @unittest.skipUnless(os.environ.get("S2_SLOW"), "full build: set S2_SLOW=1 (runs Valve's compiler)")
    def test_full_build_without_install(self):
        from source2_tools.core.pipeline import paths
        dl, cs2 = paths.find_deadlock(), paths.find_cs2()
        if not dl or not cs2:
            self.skipTest("Deadlock / CS2 not found")
        p = bpy.context.scene.source2
        p.deadlock_root, p.cs2_root = dl, cs2
        bpy.ops.source2.import_hero(code="necro")
        bpy.ops.source2.import_model(filepath=os.path.join(NECRO, "necro_head3.dmx"))
        bpy.ops.source2.fit()
        bpy.ops.source2.bind()
        p.mod_name = "uitest"
        p.install = False
        p.export_dir = os.path.join(self.ws, "export")
        self.assertEqual(bpy.ops.source2.build(), {"FINISHED"})
        out = os.path.join(p.export_dir, "necro_uitest")
        model = os.path.join("models", "heroes_wip", "necro", "necro.vmdl")
        self.assertTrue(os.path.isfile(os.path.join(out, "content", model)))
        self.assertTrue(os.path.isfile(os.path.join(out, "game", model + "_c")))
