"""The physics preview on a swap."""
import os
import unittest

import bpy

from source2_tools.bl import anim, cloth_preview, groups, hero_workflow as hw, physics
from source2_tools.core import physics as P
from source2_tools.core.formats.gltf import NamedAnimation
from source2_tools.core.pipeline import vmdl
from source2_tools.core.scene import AnimFrame

from physics_tests import BODY, custom_rig
from workflow_tests import GRAVES, graves_workspace, remove_workspace, reset


@unittest.skipUnless(os.path.isfile(os.path.join(GRAVES, "models", "heroes_wip", "necro", "necro.vmdl")),
                     "Graves assets missing")
class PreviewTests(unittest.TestCase):
    def setUp(self):
        reset()
        self.ws = graves_workspace()
        self.hero = hw.import_hero("necro", self.ws)["group"]
        custom, _a, _m = custom_rig()
        groups.copy_hero_info(self.hero, custom)
        self.fit = hw.swap(custom, self.hero, bone_map=BODY, scale_model=False)["fit"]
        self.doc = vmdl.load(hw.hero_info(self.hero)["vmdl"])

    def tearDown(self):
        remove_workspace(self.ws)

    def _clip(self, move=0.0, frames=31):
        sk = hw.hero_skeleton(self.hero)
        a = NamedAnimation(name="walk", fps=30.0, bones=[b.name for b in sk.bones], parents=[b.parent for b in sk.bones])
        for k in range(frames):
            fr = AnimFrame()
            for i, b in enumerate(sk.bones):
                p = b.position
                if b.name == "pelvis":
                    p = (p[0] + move * min(k, 10), p[1], p[2])
                fr.transforms[i] = (p, b.rotation)
            a.frames.append(fr)
        anim.apply_animation(a, self.fit)

    def _heads(self, frame):
        bpy.context.scene.frame_set(frame)
        return {pb.name: pb.matrix.translation.copy() for pb in self.fit.pose.bones}

    def test_standing_still_hardly_moves(self):
        self._clip()
        before = self._heads(20)
        bones, frames = cloth_preview.bake(self.fit, doc=self.doc)
        self.assertEqual((bones, frames), (len(physics.extra_bones(self.fit)), 31))
        for name, p in self._heads(20).items():
            self.assertLess((p - before[name]).length, 0.06, name)

    def test_hair_lags_behind_and_the_body_does_not_change(self):
        self._clip(6.0)
        before = self._heads(10)
        cloth_preview.bake(self.fit, doc=self.doc)
        after = self._heads(10)
        moved = {n for n in before if (after[n] - before[n]).length > 0.02}
        self.assertIn("hair_3", moved)
        self.assertTrue(all(physics.is_extra(self.fit.data.bones[n]) for n in moved))
        self.assertLess(after["hair_3"].y - after["head"].y, 10)
        act = self.fit.animation_data.action
        self.assertTrue(all(not n.startswith("hair") for n in anim.sample_action(act, self.fit)))
        again = len(act.layers[0].strips[0].channelbag(self.fit.animation_data.action_slot).fcurves)
        cloth_preview.bake(self.fit, doc=self.doc)
        self.assertEqual(len(act.layers[0].strips[0].channelbag(self.fit.animation_data.action_slot).fcurves), again)

    def test_running_speed_swings_and_stiffness_holds(self):
        self._clip()
        still = self._heads(20)["hair_3"]
        swing = []
        for k in (0.5, 2.0):
            cloth_preview.bake(self.fit, doc=self.doc, speed=300.0, stiffness={x: k for x in P.KINDS})
            swing.append((self._heads(20)["hair_3"] - still).length)
        self.assertGreater(swing[0], 0.02)
        self.assertGreater(swing[0], swing[1])

    def test_needs_an_animation(self):
        anim.go_to_bind(self.fit)
        with self.assertRaisesRegex(ValueError, "Load an animation"):
            cloth_preview.bake(self.fit, doc=self.doc)
