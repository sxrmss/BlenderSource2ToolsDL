"""Animations made to replace the hero's: keeping them on their action, reading their poses back."""
import math
import os
import unittest

import bpy
from mathutils import Quaternion

from source2_tools.bl import anim, groups, hero_workflow as hw, rig
from source2_tools.core.formats.gltf import NamedAnimation
from source2_tools.core.scene import AnimFrame, quat_mul, quat_normalize

from physics_tests import BODY, custom_rig
from workflow_tests import GRAVES, graves_workspace, remove_workspace, reset


@unittest.skipUnless(os.path.isfile(os.path.join(GRAVES, "models", "heroes_wip", "necro", "necro.vmdl")),
                     "Graves assets missing")
class ReplaceClipTests(unittest.TestCase):
    def setUp(self):
        reset()
        self.ws = graves_workspace()
        self.hero = hw.import_hero("necro", self.ws)["group"]
        self.arm = groups.armature_of(self.hero)

    def tearDown(self):
        remove_workspace(self.ws)

    def _clip(self, angle=0.4, frames=5):
        sk = hw.hero_skeleton(self.hero)
        a = NamedAnimation(name="run", fps=30.0, bones=[b.name for b in sk.bones],
                           parents=[b.parent for b in sk.bones])
        for k in range(frames):
            fr = AnimFrame()
            for i, b in enumerate(sk.bones):
                rot = b.rotation
                if b.name in ("head", "arm_upper_L"):
                    h = 0.5 * angle * (k / (frames - 1) if b.name == "head" else 1.0)     # the arm's is constant
                    rot = quat_normalize(quat_mul(rot, (0.0, 0.0, math.sin(h), math.cos(h))))
                fr.transforms[i] = (b.position, rot)
            a.frames.append(fr)
        return a

    def _same(self, clip, got, positions=True):
        for i, name in enumerate(clip.bones):
            for fr, (p, q) in zip(clip.frames, got[name]):
                p0, q0 = fr.transforms[i]
                if positions:
                    self.assertLess(math.dist(p, p0), 1e-2, name)
                self.assertLess(Quaternion((q[3],) + tuple(q[:3])).rotation_difference(
                    Quaternion((q0[3],) + tuple(q0[:3]))).angle % (2 * math.pi), 1e-2, name)

    def test_poses_read_back_as_the_clip(self):
        clip = self._clip()
        anim.apply_animation(clip, self.arm)
        act = anim.set_replacement(self.arm, "run")
        got = anim.sample_action(act, self.arm)
        self.assertEqual(len(got["head"]), 5)
        self._same(clip, got)

    def test_survives_loading_another_clip(self):
        clip = self._clip()
        anim.apply_animation(clip, self.arm)
        act = anim.set_replacement(self.arm, "run")
        anim.apply_animation(self._clip(-1.0, 3), self.arm)
        anim.go_to_bind(self.arm)
        self.assertEqual({k: v[0] for k, v in anim.replacements().items()}, {"run": act})
        self._same(clip, anim.sample_action(act, self.arm))
        self.assertIsNone(self.arm.animation_data.action)

    def test_on_the_fit_skeleton(self):
        custom, _a, _m = custom_rig()
        groups.copy_hero_info(self.hero, custom)
        fit = hw.swap(custom, self.hero, bone_map=BODY, scale_model=False)["fit"]
        clip = self._clip()
        anim.apply_animation(clip, fit, mode="game")
        got = anim.sample_action(anim.set_replacement(fit, "run"), fit)
        self.assertNotIn("hair_1", got)
        self._same(clip, got)
        anim.apply_animation(clip, fit, mode="rotation")
        got = anim.sample_action(anim.set_replacement(fit, "walk"), fit)
        self.assertIsNone(got["head"][0][0])
        self._same(clip, got, positions=False)

    def test_one_action_per_clip(self):
        anim.apply_animation(self._clip(), self.arm)
        first = anim.set_replacement(self.arm, "run")
        anim.apply_animation(self._clip(), self.arm)
        second = anim.set_replacement(self.arm, "run")
        self.assertNotEqual(first, second)
        self.assertEqual(anim.replacements()["run"][0], second)
        anim.set_replacement(self.arm, None)
        self.assertEqual(anim.replacements(), {})

    def test_fitting_again_is_noticed(self):
        custom, _a, _m = custom_rig()
        groups.copy_hero_info(self.hero, custom)
        fit = hw.swap(custom, self.hero, bone_map=BODY, scale_model=False)["fit"]
        anim.apply_animation(self._clip(), fit)
        act = anim.set_replacement(fit, "run")
        anim.go_to_bind(fit)
        self.assertEqual(anim.moved_bones(act, fit), [])
        fit = hw.swap(custom, self.hero, bone_map=BODY, scale_model=False)["fit"]
        self.assertEqual(anim.moved_bones(act, fit), [], "the same fit")
        with rig.edit_mode(fit) as ebs:
            ebs["arm_upper_L"].head.z -= 0.1
        self.assertIn("arm_upper_L", anim.moved_bones(act, fit))
        self.assertNotIn("head", anim.moved_bones(act, fit))

    def test_embedded_animations_cannot_be_replaced(self):
        with self.assertRaisesRegex(Exception, "not a gameplay animation"):
            anim.check_replaceable(self.arm, "dmx/ui_shop")
