"""bl.anim: baking clips onto armatures (game / rotation-only, root motion, clear/bind, performance)."""
import math
import os
import random
import time
import unittest

import bpy
from mathutils import Matrix

from source2_tools.bl import anim, convert, groups, importer, rig
from source2_tools.core import scene as S
from source2_tools.core.formats.gltf import NamedAnimation

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NECRO = os.path.join(ROOT, "assets", "graves_original", "models", "heroes_wip", "necro")


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _rand_quat(rng, mx=1.0):
    ax = [rng.uniform(-1, 1) for _ in range(3)]
    n = math.sqrt(sum(a * a for a in ax)) or 1.0
    ang = rng.uniform(-mx, mx) * math.pi
    s = math.sin(ang / 2)
    return S.quat_normalize((ax[0] / n * s, ax[1] / n * s, ax[2] / n * s, math.cos(ang / 2)))


def _skeleton(rng, n=8):
    names = ["root_motion", "pelvis", "spine_0", "spine_1", "arm_L", "hand_L", "leg_R", "foot_R"][:n]
    parents = [-1, 0, 1, 2, 3, 4, 1, 6][:n]
    sk = S.Skeleton()
    for nm, p in zip(names, parents):
        sk.bones.append(S.Bone(nm, p, (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(0, 10)), _rand_quat(rng)))
    return sk


def _make_anim(rng, sk, nframes, name="t"):
    a = NamedAnimation(name=name, fps=30.0, bones=[b.name for b in sk.bones], parents=[b.parent for b in sk.bones],
                       duration=(nframes - 1) / 30.0)
    for _f in range(nframes):
        fr = S.AnimFrame()
        for i, b in enumerate(sk.bones):
            pos = (b.position[0] + rng.uniform(-1, 1), b.position[1] + rng.uniform(-1, 1),
                   b.position[2] + rng.uniform(-1, 1))
            fr.transforms[i] = (pos, _rand_quat(rng))
        a.frames.append(fr)
    return a


def _expected_world(sk, a, frame):
    tmp = S.Skeleton([S.Bone(b.name, b.parent, a.frames[frame].transforms[i][0], a.frames[frame].transforms[i][1])
                      for i, b in enumerate(sk.bones)])
    return tmp.world_transforms()


def _import(sk, name="synth_hero", kind="hero"):
    res = importer.import_scene(S.Scene(skeleton=sk), {"name": name, "kind": kind})
    return res["armature"], res["bones"]


class AnimTests(unittest.TestCase):
    def setUp(self):
        reset()
        self.rng = random.Random(7)
        self.sk = _skeleton(self.rng)
        self.arm, self.names = _import(self.sk)

    def test_hair_follows_moving_parent_and_rebakes_deterministically(self):
        clip = _make_anim(self.rng, self.sk, 8)
        strand, tip = (self.arm.data.bones[self.names[i]] for i in (4, 5))
        for i, b in ((4, strand), (5, tip)):
            b["s2_extra"] = 1
            b["s2_phys_kind"] = "hair"
            b["s2_phys_chain"] = "strand"
            b["s2_phys_sim"] = int(i == 5)
            for frame in clip.frames:
                del frame.transforms[i]
        rotations = []
        for _ in range(2):
            anim.apply_animation(clip, self.arm)
            bpy.context.scene.frame_set(5)
            rotations.append(self.arm.pose.bones[strand.name].rotation_quaternion.copy())
        self.assertGreater(rotations[0].angle, 0.001)
        self.assertAlmostEqual(abs(rotations[0].dot(rotations[1])), 1.0, places=5)

    def _check_world(self, a, frame, arm=None, names=None, tol_p=2e-5, tol_q=2e-5, rotation_only=False):
        arm = arm or self.arm
        names = names or self.names
        bpy.context.scene.frame_set(1 + frame)
        exp = _expected_world(self.sk, a, frame)
        for i, b in enumerate(self.sk.bones):
            f = rig.pose_frame(arm.pose.bones[names[i]])
            ep, eq = exp[i]
            if not rotation_only:
                want = convert.pos_to_bl(ep)
                self.assertTrue(all(abs(x - y) < tol_p for x, y in zip(f.translation, want)),
                                "%s f%d pos %s != %s" % (b.name, frame, tuple(f.translation), want))
            q = f.to_quaternion()
            d = abs(q.dot(convert.quat_to_bl(eq)))
            self.assertAlmostEqual(d, 1.0, delta=tol_q, msg="%s f%d rot" % (b.name, frame))

    def test_game_mode_world_space(self):
        a = _make_anim(self.rng, self.sk, 6)
        st = anim.apply_animation(a, self.arm, mode="game")
        self.assertEqual(st["bones"], 8)
        sc = bpy.context.scene
        self.assertEqual((sc.frame_start, sc.frame_end), (1, 6))
        self.assertEqual(sc.render.fps, 30)
        act = self.arm.animation_data.action
        self.assertTrue(act is not None and act.is_action_layered)
        self.assertEqual(self.arm[anim.PROP_ANIM], "t")
        for pb in self.arm.pose.bones:
            self.assertEqual(pb.rotation_mode, "QUATERNION")
        for f in range(6):
            self._check_world(a, f)

    def test_euler_bones_become_quaternion(self):
        for pb in self.arm.pose.bones:
            pb.rotation_mode = "ZYX"
        a = _make_anim(self.rng, self.sk, 5)
        anim.apply_animation(a, self.arm, mode="game")
        for f in range(5):
            self._check_world(a, f)

    def test_rotation_only_keeps_bone_lengths(self):
        a = _make_anim(self.rng, self.sk, 4)
        bones = self.arm.data.bones
        rest_local = {}
        for i, nm in enumerate(self.names):
            b = bones[nm]
            f = rig.frame_of(b)
            rest_local[i] = (rig.frame_of(b.parent).inverted() @ f) if b.parent else f
        anim.apply_animation(a, self.arm, mode="rotation")
        for fr in range(4):
            bpy.context.scene.frame_set(1 + fr)
            for i, nm in enumerate(self.names):
                pb = self.arm.pose.bones[nm]
                f = rig.pose_frame(pb)
                local = (rig.pose_frame(pb.parent).inverted() @ f) if pb.parent else f
                if i == 0:
                    self.assertLess((local.translation - rest_local[i].translation).length, 1e-5)
                elif self.sk.bones[i].parent > 0:          # not a child of the root: rest length kept
                    self.assertAlmostEqual(local.translation.length, rest_local[i].translation.length, places=5)
            self._check_world(a, fr, rotation_only=True)

    def test_rotation_alias(self):
        a = _make_anim(self.rng, self.sk, 3)
        anim.apply_animation(a, self.arm, mode="rotation_only")
        with self.assertRaises(ValueError):
            anim.apply_animation(a, self.arm, mode="bogus")

    def test_strip_root_motion(self):
        a = _make_anim(self.rng, self.sk, 5)
        anim.apply_animation(a, self.arm, mode="game", strip_root_motion=True)
        root = self.arm.pose.bones[self.names[0]]
        bpy.context.scene.frame_set(1)
        t0 = rig.pose_frame(root).translation.copy()
        for f in range(1, 5):
            bpy.context.scene.frame_set(1 + f)
            self.assertLess((rig.pose_frame(root).translation - t0).length, 1e-6)
        self.assertLess((t0 - __import__("mathutils").Vector(convert.pos_to_bl(a.frames[0].transforms[0][0]))).length,
                        1e-5)

    def test_clear_and_bind(self):
        a = _make_anim(self.rng, self.sk, 4)
        anim.apply_animation(a, self.arm)
        self.assertIsNotNone(self.arm.animation_data.action)
        n_actions = len(bpy.data.actions)
        anim.apply_animation(a, self.arm)            # re-bake replaces our action
        self.assertEqual(len(bpy.data.actions), n_actions)
        anim.clear_animation(self.arm)
        self.assertIsNone(self.arm.animation_data.action)
        self.assertEqual(len(bpy.data.actions), 0)
        bpy.context.view_layer.update()
        for pb in self.arm.pose.bones:
            self.assertTrue(all(abs(pb.matrix_basis[r][c] - Matrix.Identity(4)[r][c]) < 1e-9
                                for r in range(4) for c in range(4)))
            self.assertLess((pb.matrix - pb.bone.matrix_local).to_translation().length, 1e-9)
        anim.apply_animation(a, self.arm)
        self._check_world(a, 2)
        anim.go_to_bind(self.arm)
        self.assertIsNone(self.arm.animation_data.action)

    def test_fit_skeleton_with_different_rest(self):
        """Another rest pose (fitted proportions, other bone orientations): game mode still lands on the clip."""
        fit_sk = _skeleton(random.Random(99))
        arm2, names2 = _import(fit_sk, "synth_fit", "fit")
        a = _make_anim(self.rng, self.sk, 4)
        anim.apply_animation(a, arm2, mode="game")
        for f in range(4):
            self._check_world(a, f, arm=arm2, names=names2)

    def test_unmapped_bones_skipped_and_unkeyed_kept(self):
        a = _make_anim(self.rng, self.sk, 3)
        a.bones = list(a.bones)
        a.bones[7] = "not_a_bone"                     # foot_R not driven by the clip
        foot = self.arm.pose.bones["foot_R"]
        st = anim.apply_animation(a, self.arm)
        self.assertEqual(st["skipped"], ["not_a_bone"])
        self.assertEqual(st["bones"], 7)
        bpy.context.scene.frame_set(2)
        leg = self.arm.pose.bones["leg_R"]
        rel_rest = rig.frame_of(leg.bone).inverted() @ rig.frame_of(foot.bone)
        rel_pose = rig.pose_frame(leg).inverted() @ rig.pose_frame(foot)
        self.assertLess((rel_rest.translation - rel_pose.translation).length, 1e-5)

    def test_performance_196_bones_60_frames(self):
        reset()
        rng = random.Random(3)
        sk = S.Skeleton()
        for i in range(196):
            sk.bones.append(S.Bone("b%d" % i, -1 if i == 0 else (i - 1 if i % 7 else max(0, i - 5)),
                                   (1.0, rng.uniform(-1, 1), 0.0), _rand_quat(rng, 0.2)))
        arm, _n = _import(sk, "big")
        a = _make_anim(rng, sk, 60)
        t = time.time()
        st = anim.apply_animation(a, arm)
        dt = time.time() - t
        print("\napply 196 bones x 60 frames: %.2fs (%d keys)" % (dt, st["keys"]))
        self.assertEqual(st["bones"], 196)
        self.assertLess(dt, 5.0)

    def test_find_skeletons_and_codename(self):
        col = groups.group_of(self.arm)
        col[groups.ATTR_CODE] = "hero_necro"
        found = anim.find_skeletons()
        self.assertEqual(found[0][1], self.arm)
        self.assertEqual(found[0][2], "hero")
        self.assertEqual(anim.codename_of(self.arm), "necro")
        fit_arm, _n = _import(_skeleton(random.Random(1)), "necro_fit", "fit")
        kinds = {k: o for _l, o, k in anim.find_skeletons()}
        self.assertIs(kinds["fit"], fit_arm)
        self.assertEqual(anim.codename_of(fit_arm), "necro")
        self.assertEqual(len(anim.find_skeletons()), 2)

    def test_clip_helpers(self):
        from source2_tools.core.pipeline.anim_export import ClipInfo
        clips = [ClipInfo("weapon_run_n", "nm", "weapon_run_n", "x"), ClipInfo("idle", "nm", "idle", "y"),
                 ClipInfo("dmx/run_n", "dmx", "run_n", "run_n")]
        self.assertEqual([c.name for c in anim.filter_clips(clips, "RUN")], ["weapon_run_n", "dmx/run_n"])
        self.assertEqual([c.name for c in anim.filter_clips(clips, "run weapon")], ["weapon_run_n"])
        self.assertEqual(len(anim.filter_clips(clips, "")), 3)

    @unittest.skipUnless(os.path.isfile(os.path.join(NECRO, "necro_run_n.dmx")), "necro assets missing")
    def test_graves_dmx_clip_game_mode(self):
        from source2_tools.core.formats import dmx_model
        reset()
        sc = dmx_model.load_scene(os.path.join(NECRO, "necro_necro.dmx"))
        sc.meshes = []                                  # skeleton only: keeps the test fast
        res = importer.import_scene(sc, {"name": "necro_hero", "kind": "hero", "textures": False})
        arm = res["armature"]
        a = anim.load_animation_file(os.path.join(NECRO, "necro_run_n.dmx"))
        t = time.time()
        st = anim.apply_animation(a, arm, mode="game")
        print("\nnecro run_n: %d bones, %d frames, %.2fs" % (st["bones"], st["frames"], time.time() - t))
        self.assertGreater(st["bones"], 50)
        fr = min(3, len(a.frames) - 1)
        bpy.context.scene.frame_set(1 + fr)
        # expected world frames of the clip (bones keyed every frame, hierarchy from the clip)
        world = {}
        for bi, nm in enumerate(a.bones):
            if bi not in a.frames[fr].transforms:
                continue
            p, q = a.frames[fr].transforms[bi]
            loc = convert.matrix_from_source(p, q)
            par = a.parents[bi]
            if par < 0:
                world[bi] = loc
            elif par in world:
                world[bi] = world[par] @ loc
        bmap = anim.bone_map(arm)
        checked = 0
        for bi, m in world.items():
            bn = bmap.get(a.bones[bi].lower())
            if bn is None:
                continue
            f = rig.pose_frame(arm.pose.bones[bn])
            self.assertLess((f.translation - m.translation).length, 2e-4, a.bones[bi])
            self.assertGreater(abs(f.to_quaternion().dot(m.to_quaternion())), 1 - 1e-4, a.bones[bi])
            checked += 1
        self.assertGreater(checked, 50)
