"""Skeleton fitting, binding, weight tools and helper-bone display (bl/skeleton_fit.py, skin_tools.py, display.py).

Synthetic hero + custom humanoid built in Source space (inches) and imported with bl.importer; every hero bone has
its own arbitrary orientation so frame maths is really exercised.
"""
import math
import os
import tempfile
import unittest

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

from source2_tools.bl import convert, display, exporter, groups, importer, rig
from source2_tools.bl import skeleton_fit as sf
from source2_tools.bl import skin_tools
from source2_tools.core import scene as S

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NECRO = os.path.join(ROOT, "assets", "graves_original", "models", "heroes_wip", "necro")

# (name, parent, world position in Source space (x fwd, y left, z up), inches)
HERO = [
    ("root_motion", -1, (0, 0, 0)), ("pelvis", 0, (0, 0, 38)), ("spine_0", 1, (0, 0, 42)), ("spine_1", 2, (0, 0, 48)),
    ("spine_2", 3, (0, 0, 56)), ("neck_0", 4, (0, 0, 60)), ("head", 5, (0, 0, 64)), ("head_end", 6, (0, 0, 72)),
    ("clavicle_L", 4, (0, 2, 58)), ("arm_upper_L", 8, (0, 7, 58)), ("arm_upper_L_TWIST", 9, (0, 9.5, 53)),
    ("arm_lower_L", 9, (0, 12, 48)), ("hand_L", 11, (0, 16, 40)), ("hand_end_L", 12, (0, 17, 36)),
    ("clavicle_R", 4, (0, -2, 58)), ("arm_upper_R", 14, (0, -7, 58)), ("arm_upper_R_TWIST", 15, (0, -9.5, 53)),
    ("arm_lower_R", 15, (0, -12, 48)), ("hand_R", 17, (0, -16, 40)), ("hand_end_R", 18, (0, -17, 36)),
    ("leg_upper_L", 1, (0, 3, 36)), ("leg_lower_L", 20, (0, 3, 20)), ("ankle_L", 21, (0, 3, 4)),
    ("ball_L", 22, (4, 3, 1)), ("ball_end_L", 23, (8, 3, 1)),
    ("leg_upper_R", 1, (0, -3, 36)), ("leg_lower_R", 25, (0, -3, 20)), ("ankle_R", 26, (0, -3, 4)),
    ("ball_R", 27, (4, -3, 1)), ("ball_end_R", 28, (8, -3, 1)),
    ("weapon_target_hand_L", 12, (0, 0, 0)),
    ("weapon", 0, (0, 0, 0)),
]
# custom skeleton (ValveBiped names), T-pose, ~10% bigger
CUSTOM = [
    ("ValveBiped.Bip01_Pelvis", -1, (0, 0, 42)), ("ValveBiped.Bip01_Spine", 0, (0, 0, 46)),
    ("ValveBiped.Bip01_Spine1", 1, (0, 0, 53)), ("ValveBiped.Bip01_Spine2", 2, (0, 0, 62)),
    ("ValveBiped.Bip01_Neck1", 3, (0, 0, 66)), ("ValveBiped.Bip01_Head1", 4, (0, 0, 70)),
    ("ValveBiped.Bip01_L_Clavicle", 3, (0, 2, 64)), ("ValveBiped.Bip01_L_UpperArm", 6, (0, 8, 64)),
    ("ValveBiped.Bip01_L_Forearm", 7, (0, 22, 64)), ("ValveBiped.Bip01_L_Hand", 8, (0, 36, 64)),
    ("ValveBiped.Bip01_R_Clavicle", 3, (0, -2, 64)), ("ValveBiped.Bip01_R_UpperArm", 10, (0, -8, 64)),
    ("ValveBiped.Bip01_R_Forearm", 11, (0, -22, 64)), ("ValveBiped.Bip01_R_Hand", 12, (0, -36, 64)),
    ("ValveBiped.Bip01_L_Thigh", 0, (0, 4, 39)), ("ValveBiped.Bip01_L_Calf", 14, (0, 4, 22)),
    ("ValveBiped.Bip01_L_Foot", 15, (0, 4, 4)), ("ValveBiped.Bip01_L_Toe0", 16, (5, 4, 1)),
    ("ValveBiped.Bip01_R_Thigh", 0, (0, -4, 39)), ("ValveBiped.Bip01_R_Calf", 18, (0, -4, 22)),
    ("ValveBiped.Bip01_R_Foot", 19, (0, -4, 4)), ("ValveBiped.Bip01_R_Toe0", 20, (5, -4, 1)),
]
BM = {
    "ValveBiped.Bip01_Pelvis": "pelvis", "ValveBiped.Bip01_Spine": "spine_0", "ValveBiped.Bip01_Spine1": "spine_1",
    "ValveBiped.Bip01_Spine2": "spine_2", "ValveBiped.Bip01_Neck1": "neck_0", "ValveBiped.Bip01_Head1": "head",
    "ValveBiped.Bip01_L_Clavicle": "clavicle_L", "ValveBiped.Bip01_L_UpperArm": "arm_upper_L",
    "ValveBiped.Bip01_L_Forearm": "arm_lower_L", "ValveBiped.Bip01_L_Hand": "hand_L",
    "ValveBiped.Bip01_R_Clavicle": "clavicle_R", "ValveBiped.Bip01_R_UpperArm": "arm_upper_R",
    "ValveBiped.Bip01_R_Forearm": "arm_lower_R", "ValveBiped.Bip01_R_Hand": "hand_R",
    "ValveBiped.Bip01_L_Thigh": "leg_upper_L", "ValveBiped.Bip01_L_Calf": "leg_lower_L",
    "ValveBiped.Bip01_L_Foot": "ankle_L", "ValveBiped.Bip01_L_Toe0": "ball_L",
    "ValveBiped.Bip01_R_Thigh": "leg_upper_R", "ValveBiped.Bip01_R_Calf": "leg_lower_R",
    "ValveBiped.Bip01_R_Foot": "ankle_R", "ValveBiped.Bip01_R_Toe0": "ball_R",
}
TOL = 1e-4       # metres


def q_axis(axis, deg):
    h = math.radians(deg) / 2
    s = math.sin(h)
    n = math.sqrt(sum(a * a for a in axis))
    return (axis[0] / n * s, axis[1] / n * s, axis[2] / n * s, math.cos(h))


def _skeleton(table, rotate=True):
    """Local bones from world positions; with ``rotate`` every bone gets its own world orientation."""
    axes = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1))
    worlds = [q_axis(axes[i % 6], (17 * i) % 160 - 70) if rotate else (0.0, 0.0, 0.0, 1.0)
              for i in range(len(table))]
    sk = S.Skeleton()
    for i, (name, par, w) in enumerate(table):
        if par < 0:
            sk.bones.append(S.Bone(name, -1, tuple(float(x) for x in w), worlds[i]))
            continue
        qp = S.quat_conj(worlds[par])
        pw = table[par][2]
        pos = S.quat_rotate(qp, tuple(float(w[k] - pw[k]) for k in range(3)))
        sk.bones.append(S.Bone(name, par, pos, S.quat_normalize(S.quat_mul(qp, worlds[i]))))
    return sk


def _mesh(table, name, skinned=True):
    """One small triangle per bone, weighted to the bone (+ blend with its parent)."""
    pos, faces, weights = [], [], []
    for bi, (_n, par, w) in enumerate(table):
        base = len(pos)
        for dx, dy, dz in ((1.0, 0.0, 0.0), (-0.5, 0.9, 0.0), (-0.5, -0.9, 0.0)):
            pos.append((w[0] + dx, w[1] + dy, w[2] + dz))
            weights.append([(bi, 0.7), (par, 0.3)] if par >= 0 else [(bi, 1.0)])
        faces.append((base, base + 1, base + 2))
    return S.Mesh(name=name, positions=pos, faces=faces, weights=weights if skinned else [])


def make_hero(code="tt"):
    sc = S.Scene(skeleton=_skeleton(HERO), meshes=[_mesh(HERO, "body")], source_path="hero.dmx")
    res = importer.import_scene(sc, {"name": "%s_hero" % code, "kind": "hero", "textures": False})
    tmp = tempfile.mkdtemp()
    for a, v in ((groups.ATTR_CODE, code), (groups.ATTR_WS, tmp), (groups.ATTR_VMDL, tmp + "/x.vmdl"),
                 (groups.ATTR_DIR, tmp)):
        groups.set_str(res["collection"], a, v)
    return res


def make_custom(name="demo_custom", skinned=True):
    sc = S.Scene(skeleton=_skeleton(CUSTOM, rotate=False) if skinned else S.Skeleton(),
                 meshes=[_mesh(CUSTOM, "cbody", skinned)], source_path="c.dmx")
    return importer.import_scene(sc, {"name": name, "kind": "custom", "textures": False})


def bpos(arm, name):
    return arm.matrix_world @ rig.frame_of(arm.data.bones[name]).translation


def points(obj):
    return [obj.matrix_world @ v.co for v in obj.data.vertices]


def deformed(obj):
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    out = [obj.matrix_world @ v.co for v in me.vertices]
    ev.to_mesh_clear()
    return out


def center(obj):
    pts = deformed(obj)
    return sum(pts, Vector()) / len(pts)


def close(a, b, tol=TOL):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def cube(name, at, size, collection=None):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=size)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(obj)
    me.transform(Matrix.Translation(Vector(at)))
    return obj


def weights_of(obj):
    return skin_tools.read_weights(obj)


class RigTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.hero = make_hero()
        self.custom = make_custom()
        self.hcol = self.hero["collection"]
        self.fit = sf.create_fit_skeleton(self.hcol)
        self.arm = self.fit["armature"]
        self.src = self.custom["armature"]

    def fitted(self):
        sf.auto_fit(self.arm, self.src, BM)

    def bound(self):
        self.fitted()
        m = sf.bind_to_fit(self.custom["meshes"], self.arm, "retarget", BM, self.hcol)["meshes"][0]
        return m

    def rigid_cube(self, name, at, bone, size=0.002):
        c = cube(name, at, size)
        importer.set_weights(c, [[(bone, 1.0)]] * len(c.data.vertices))
        importer.bind(c, self.arm)
        return c

    # ---- create
    def test_synthetic_hero_frames(self):
        for i, (n, _p, w) in enumerate(HERO):
            self.assertTrue(close(bpos(self.hero["armature"], n), convert.pos_to_bl(w), 1e-5), n)

    def test_create_fit_skeleton_matches_hero(self):
        self.assertEqual(self.fit["collection"].name, "tt_fit")
        self.assertEqual(groups.kind_of(self.fit["collection"]), "fit")
        self.assertEqual(self.fit["collection"][groups.ATTR_CODE], "tt")
        hero_arm = self.hero["armature"]
        hero_names = [rig.s2_name(b) for b in rig.parent_first(list(hero_arm.data.bones))]
        self.assertEqual([rig.s2_name(self.arm.data.bones[j]) for j in self.fit["joints"]], hero_names)
        self.assertEqual([b.name for b in self.arm.data.bones], [b.name for b in hero_arm.data.bones])
        self.assertIsNot(self.arm.data, hero_arm.data)
        for b in hero_arm.data.bones:
            f, h = rig.frame_of(self.arm.data.bones[b.name]), rig.frame_of(b)
            for r in range(4):
                self.assertTrue(close(f[r], h[r], 1e-5), b.name)
            self.assertEqual(len(self.arm.data.bones[b.name][sf.PROP_DEFAULT]), 16)
        dw = sf.default_worlds(self.arm)
        self.assertTrue(close(dw["hand_L"].translation, bpos(hero_arm, "hand_L"), 1e-5))
        self.assertEqual(sf.validate_fit_skeleton(self.arm, self.hcol), [])
        self.assertIs(sf.find_fit(self.hcol), self.arm)
        self.assertIs(sf.hero_group_of(self.arm), self.hcol)

    def test_validate_catches_missing_renamed_reparented(self):
        self.arm.data.bones["head_end"][rig.PROP_NAME] = "head_tip"
        errs = sf.validate_fit_skeleton(self.arm, self.hcol)
        self.assertTrue(any("head_end" in e for e in errs), errs)
        self.arm.data.bones["head_end"][rig.PROP_NAME] = "head_end"
        self.assertEqual(sf.validate_fit_skeleton(self.arm, self.hcol), [])
        with rig.edit_mode(self.arm) as ebs:
            ebs.remove(ebs["ball_end_L"])
        self.assertTrue(any("ball_end_L" in e and "missing" in e for e in sf.validate_fit_skeleton(self.arm, self.hcol)))
        self.arm = sf.create_fit_skeleton(self.hcol)["armature"]
        with rig.edit_mode(self.arm) as ebs:
            ebs["hand_end_L"].parent = ebs["arm_lower_L"]
        self.assertTrue(any("parented" in e for e in sf.validate_fit_skeleton(self.arm, self.hcol)))

    # ---- auto fit
    def test_auto_fit_places_joints_on_source(self):
        res = sf.auto_fit(self.arm, self.src, BM)
        self.assertEqual(res["mapped"], len(BM))
        for s, d in BM.items():
            self.assertTrue(close(bpos(self.arm, d), bpos(self.src, s)), d)
        self.assertTrue(close(bpos(self.arm, "root_motion"), (0, 0, 0)))
        self.assertTrue(close(bpos(self.arm, "weapon_target_hand_L"), (0, 0, 0)))
        a, b, t = bpos(self.arm, "arm_upper_L"), bpos(self.arm, "arm_lower_L"), bpos(self.arm, "arm_upper_L_TWIST")
        self.assertTrue(close(a + (b - a) * 0.5, t))            # twist keeps its fraction along the segment
        dw = sf.default_worlds(self.arm)
        h, e = bpos(self.arm, "hand_L"), bpos(self.arm, "hand_end_L")
        ratio = (h - bpos(self.arm, "arm_lower_L")).length / (dw["hand_L"].translation -
                                                              dw["arm_lower_L"].translation).length
        self.assertAlmostEqual((e - h).length / (dw["hand_end_L"].translation - dw["hand_L"].translation).length,
                               ratio, 3)                     # end bone keeps its length ratio
        for b in self.arm.data.bones:                          # frames stay rigid (no scale)
            m = rig.frame_of(b).to_3x3()
            for k in range(3):
                self.assertAlmostEqual(m.col[k].length, 1.0, 4)
        self.assertEqual(sf.validate_fit_skeleton(self.arm, self.hcol), [])

    def test_auto_fit_keeps_hero_axis_convention(self):
        dw = sf.default_worlds(self.arm)
        self.fitted()
        for parent, child in (("arm_upper_L", "arm_lower_L"), ("arm_lower_L", "hand_L"),
                              ("leg_upper_R", "leg_lower_R"), ("spine_1", "spine_2")):
            local = dw[parent].to_3x3().inverted() @ (dw[child].translation - dw[parent].translation)
            new_dir = rig.frame_of(self.arm.data.bones[parent]).to_3x3() @ local
            want = bpos(self.arm, child) - bpos(self.arm, parent)
            self.assertTrue(close(new_dir.normalized(), want.normalized(), 1e-4), (parent, child))

    # ---- bind
    def test_bind_retarget_keeps_mesh_shape(self):
        orig = points(self.custom["meshes"][0])
        m = self.bound()
        self.assertIs(groups.mesh_armature(m), self.arm)
        self.assertIsNot(m, self.custom["meshes"][0])
        new = deformed(m)
        self.assertEqual(len(orig), len(new))
        for a, b in zip(orig, new):
            self.assertTrue(close(a, b))
        bones = self.arm.data.bones
        for d in weights_of(m):
            self.assertAlmostEqual(sum(d.values()), 1.0, 4)
            self.assertLessEqual(len(d), 4)
            self.assertTrue(all(g in bones for g in d))
        self.assertTrue(all(g.name in bones for g in m.vertex_groups))
        self.assertEqual(groups.mesh_armature(self.custom["meshes"][0]), self.src)   # original untouched
        for a, b in zip(orig, points(self.custom["meshes"][0])):
            self.assertTrue(close(a, b))

    def test_pose_deforms_fitted_mesh(self):
        m = self.bound()
        before = deformed(m)
        pb = self.arm.pose.bones["arm_upper_L"]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((0, 0, 1), math.radians(40))
        after = deformed(m)
        self.assertTrue(any(not close(a, b, 1e-3) for a, b in zip(before, after)))

    def test_hero_transfer_for_unskinned_mesh(self):
        bare = make_custom("bare_custom", skinned=False)
        self.fitted()
        orig = points(bare["meshes"][0])
        hero_rest = {b.name: rig.frame_of(b).copy() for b in self.hero["armature"].data.bones}
        res = sf.bind_to_fit(bare["meshes"], self.arm, "hero_transfer", BM, self.hcol)
        m = res["meshes"][0]
        self.assertIs(groups.mesh_armature(m), self.arm)
        for a, b in zip(orig, deformed(m)):
            self.assertTrue(close(a, b))
        for b in self.hero["armature"].data.bones:              # the hero is untouched
            self.assertTrue(close(rig.frame_of(b).translation, hero_rest[b.name].translation, 1e-6))
        ws = weights_of(m)
        for d in ws:
            self.assertAlmostEqual(sum(d.values()), 1.0, 4)
        # the vertex sitting on the custom left hand gets the fitted hand's weights
        hand_v = [i for i, (n, _p, _w) in enumerate(CUSTOM) if n.endswith("L_Hand")][0] * 3
        self.assertEqual(max(ws[hand_v].items(), key=lambda t: t[1])[0], "hand_L")

    def test_retarget_without_weights_falls_back_to_hero_transfer(self):
        bare = make_custom("bare_custom", skinned=False)
        self.fitted()
        m = sf.bind_to_fit(bare["meshes"], self.arm, "retarget", BM, self.hcol)["meshes"][0]
        self.assertTrue(all(weights_of(m)))

    def test_auto_bind(self):
        blob = cube("blob", (0.0, 0.0, 1.2), 0.4)
        res = sf.bind_to_fit([blob], self.arm, "auto", BM, self.hcol)
        m = res["meshes"][0]
        self.assertIs(groups.mesh_armature(m), self.arm)
        deform = set(sf.deform_joints(self.arm))
        ws = weights_of(m)
        self.assertEqual(len(ws), 8)
        for d in ws:
            self.assertTrue(d)
            self.assertLessEqual(len(d), 4)
            self.assertAlmostEqual(sum(d.values()), 1.0, 4)
            self.assertTrue(set(d) <= deform, d)
        for a, b in zip(points(blob), deformed(m)):
            self.assertTrue(close(a, b))

    # ---- export
    def test_export_skeleton_is_fitted_bind_in_hero_order(self):
        m = self.bound()
        fitted = {rig.s2_name(b): bpos(self.arm, b.name) for b in self.arm.data.bones}
        pb = self.arm.pose.bones["arm_upper_L"]          # a posed bone does not change the exported bind pose
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((0, 0, 1), math.radians(33))
        sc = exporter.export_scene([m])
        hero_sk, _n = exporter.collect_skeleton(self.hero["armature"])
        self.assertEqual([b.name for b in sc.skeleton.bones], [b.name for b in hero_sk.bones])
        self.assertEqual(len(sc.skeleton.bones), len(HERO))
        self.assertEqual([b.parent for b in sc.skeleton.bones], [b.parent for b in hero_sk.bones])
        for b, (w, _q) in zip(sc.skeleton.bones, sc.skeleton.world_transforms()):
            self.assertTrue(close(convert.pos_to_bl(w), fitted[b.name], 1e-4), b.name)
        orig = self.custom["meshes"][0].data.vertices
        for p, v in zip(sc.meshes[0].positions, orig):        # the authored mesh is what gets exported
            self.assertTrue(close(p, convert.pos_to_source(self.custom["meshes"][0].matrix_world @ v.co), 1e-3))

    # ---- rebind
    def test_rebind_keeps_weights_and_shape(self):
        m = self.bound()
        orig = deformed(m)
        w0 = weights_of(m)
        pb = self.arm.pose.bones["arm_lower_L"]
        pb.location = (0.0, 0.05, 0.02)
        bpy.context.view_layer.update()
        posed = rig.pose_frame(pb).copy()
        self.assertFalse(all(close(a, b, 1e-3) for a, b in zip(orig, deformed(m))))
        sf.rebind_keep_weights(m)
        self.assertTrue(skin_tools.is_at_rest(self.arm))
        self.assertTrue(close(rig.frame_of(self.arm.data.bones["arm_lower_L"]).translation, posed.translation))
        for a, b in zip(orig, deformed(m)):
            self.assertTrue(close(a, b))
        for a, b in zip(w0, weights_of(m)):
            self.assertEqual(set(a), set(b))
            for k in a:
                self.assertAlmostEqual(a[k], b[k], 5)

    # ---- manual helpers
    def test_mirror_fit_l_to_r(self):
        self.fitted()
        p = bpos(self.arm, "arm_lower_L")
        sf.move_joint_keep_children(self.arm, "arm_lower_L", p + Vector((0.04, 0.05, -0.02)), keep_children=False)
        n = sf.mirror_fit(self.arm, "L->R")
        self.assertGreater(n, 5)
        for l, r in (("arm_lower_L", "arm_lower_R"), ("hand_L", "hand_R"), ("leg_lower_L", "leg_lower_R"),
                     ("arm_upper_L_TWIST", "arm_upper_R_TWIST"), ("ball_end_L", "ball_end_R")):
            a, b = bpos(self.arm, l), bpos(self.arm, r)
            self.assertTrue(close((-a.x, a.y, a.z), b), (l, r))
        # the mirrored joint's fitted delta rotation is the mirror of the source's
        dw = sf.default_worlds(self.arm)
        Sm = Matrix.Diagonal((-1.0, 1.0, 1.0))
        dl = rig.frame_of(self.arm.data.bones["hand_L"]).to_3x3() @ dw["hand_L"].to_3x3().inverted()
        dr = rig.frame_of(self.arm.data.bones["hand_R"]).to_3x3() @ dw["hand_R"].to_3x3().inverted()
        for r in range(3):
            self.assertTrue(close((Sm @ dl @ Sm)[r], dr[r], 1e-4))
        h = bpos(self.arm, "hand_R")
        sf.move_joint_keep_children(self.arm, "hand_R", h + Vector((-0.05, 0, 0)))
        sf.mirror_fit(self.arm, "R->L")
        a, b = bpos(self.arm, "hand_L"), bpos(self.arm, "hand_R")
        self.assertTrue(close((-a.x, a.y, a.z), b))

    def test_reset_joint_and_report(self):
        self.fitted()
        rows, text = sf.fit_report(self.arm, BM, self.src)
        d = {r[0]: r for r in rows}
        self.assertGreater(d["hand_L"][1], 0.01)
        self.assertTrue(d["hand_L"][2])
        self.assertFalse(d["root_motion"][2])
        self.assertIn("hand_L", text)
        sf.reset_joint(self.arm, "hand_L")
        b = self.arm.data.bones["hand_L"]
        local = rig.frame_of(b.parent).inverted() @ rig.frame_of(b)
        for r in range(3):                                      # hero local frame under the fitted parent
            self.assertTrue(close(local[r], sf.default_local(b)[r], 1e-4))
        sf.reset_all(self.arm)
        for b in self.hero["armature"].data.bones:
            f, h = rig.frame_of(self.arm.data.bones[b.name]), rig.frame_of(b)
            for r in range(3):
                self.assertTrue(close(f[r], h[r], 1e-4), b.name)

    def test_snap_joint_to_selection_keeps_children(self):
        c = cube("snapcube", (0.3, 0.1, 1.2), 0.05)
        for v in c.data.vertices:
            v.select = True
        child_before = bpos(self.arm, "hand_L")
        self.arm.data.bones.active = self.arm.data.bones["arm_lower_L"]
        got = sf.snap_joint_to_selection(self.arm, meshes=[c])
        self.assertTrue(close(got, (0.3, 0.1, 1.2)))
        self.assertTrue(close(bpos(self.arm, "arm_lower_L"), (0.3, 0.1, 1.2)))
        self.assertTrue(close(bpos(self.arm, "hand_L"), child_before))
        # the parent and the joint were re-aimed: upper arm points at the new elbow
        dw = sf.default_worlds(self.arm)
        local = dw["arm_upper_L"].to_3x3().inverted() @ (dw["arm_lower_L"].translation - dw["arm_upper_L"].translation)
        d = rig.frame_of(self.arm.data.bones["arm_upper_L"]).to_3x3() @ local
        want = bpos(self.arm, "arm_lower_L") - bpos(self.arm, "arm_upper_L")
        self.assertTrue(close(d.normalized(), want.normalized(), 1e-4))
        self.assertTrue(sf.toggle_fit_mode(self.arm, True))

    # ---- scale
    def test_scale_model_to_hero_uniform_keeps_weights(self):
        mesh = self.custom["meshes"][0]
        pts0 = points(mesh)
        w0 = weights_of(mesh)
        s = sf.scale_model_to_hero(self.custom["collection"], self.hcol, BM)
        self.assertLess(s, 1.0)
        self.assertGreater(s, 0.8)
        pts1 = deformed(mesh)
        for i, j in ((0, 5), (3, 40), (10, 20)):
            self.assertAlmostEqual((pts1[i] - pts1[j]).length / (pts0[i] - pts0[j]).length, s, 4)
        self.assertEqual(w0, weights_of(mesh))
        a = (bpos(self.src, "ValveBiped.Bip01_Head1") - bpos(self.src, "ValveBiped.Bip01_Pelvis")).length
        self.assertAlmostEqual(a, convert.INCH * 28 * s, 4)       # the skeleton scaled with the mesh
        self.assertAlmostEqual(sf.scale_model_to_hero(self.custom["collection"], self.hcol, BM, apply=False), 1.0, 2)

    # ---- hero proportions / weapon
    def test_match_hero_proportions_keeps_parts_joined(self):
        m = self.bound()
        start = self.rigid_cube("piece_start", bpos(self.arm, "arm_upper_L"), "arm_upper_L")
        end = self.rigid_cube("piece_end", bpos(self.arm, "arm_lower_L"), "arm_upper_L")
        hand = self.rigid_cube("piece_hand", bpos(self.arm, "hand_L"), "hand_L")
        before = (bpos(self.arm, "arm_lower_L") - bpos(self.arm, "arm_upper_L")).length
        moved = sf.match_hero_proportions([m, start, end, hand], self.arm)
        self.assertGreater(moved, 0)
        hero = self.hero["armature"]
        for b in self.arm.data.bones:                                # hero bone lengths
            if b.parent is None:
                continue
            got = (rig.frame_of(b.parent).inverted() @ rig.frame_of(b)).translation
            self.assertTrue(close(got, sf.default_local(b).translation, 1e-4), b.name)
            hl = (bpos(hero, b.name) - bpos(hero, b.parent.name)).length
            self.assertAlmostEqual((bpos(self.arm, b.name) - bpos(self.arm, b.parent.name)).length, hl, 4)
        after = (bpos(self.arm, "arm_lower_L") - bpos(self.arm, "arm_upper_L")).length
        self.assertNotAlmostEqual(before, after, 2)
        self.assertTrue(close(center(start), bpos(self.arm, "arm_upper_L"), 2e-4))   # part start stays on its joint
        self.assertTrue(close(center(end), bpos(self.arm, "arm_lower_L"), 2e-4))     # ... and reaches the next one
        self.assertTrue(close(center(hand), bpos(self.arm, "hand_L"), 1e-4))         # end parts follow rigidly
        for n in (m, start, end, hand):
            self.assertIs(groups.mesh_armature(n), self.arm)
        # rotating a joint moves the parts together: the elbow end of the upper arm stays on the forearm joint
        pb = self.arm.pose.bones["arm_upper_L"]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((0, 0, 1), math.radians(40))
        bpy.context.view_layer.update()
        elbow = self.arm.matrix_world @ rig.pose_frame(self.arm.pose.bones["arm_lower_L"]).translation
        self.assertTrue(close(center(end), elbow, 2e-4))

    def test_match_hero_proportions_keeps_children_on_their_parent_part(self):
        # torso and sleeve only (the clavicle carries no weight): the sleeve must stay on the torso's edge even
        # though the hero's shoulder sits elsewhere
        self.bound()
        shoulder = bpos(self.arm, "arm_upper_L")
        torso_edge = self.rigid_cube("torso_edge", shoulder, "spine_2")
        sleeve = self.rigid_cube("sleeve", shoulder, "arm_upper_L")
        head = self.rigid_cube("head_piece", bpos(self.arm, "head"), "head")      # torso stretches up to the head
        sf.match_hero_proportions([torso_edge, sleeve, head], self.arm)
        self.assertTrue(close(center(torso_edge), center(sleeve), 2e-4), (center(torso_edge), center(sleeve)))
        self.assertTrue(close(center(head), bpos(self.arm, "head"), 2e-4))
        # the shoulder joint itself moved (hero clavicle length), the sleeve did not detach
        self.assertGreater((bpos(self.arm, "arm_upper_L") - shoulder).length, 1e-3)

    def test_attach_as_weapon(self):
        self.bound()
        staff = cube("staff", (0, 0, 0), 1.0)
        staff.data.transform(Matrix.Diagonal((0.02, 0.02, 0.8, 1.0)))   # long along Z
        hp = bpos(self.arm, "hand_R")
        staff.data.transform(Matrix.Translation(hp + Vector((-0.1, 0.0, 0.05))))
        wj = sf.attach_as_weapon([staff], self.arm)
        self.assertEqual(rig.s2_name(self.arm.data.bones[wj]), "weapon")
        self.assertEqual([g.name for g in staff.vertex_groups], [wj])
        self.assertIs(groups.mesh_armature(staff), self.arm)
        pts = points(staff)
        mid = [(min(p[i] for p in pts) + max(p[i] for p in pts)) / 2 for i in range(3)]
        w = bpos(self.arm, wj)
        self.assertAlmostEqual(mid[0], w.x, 4)                 # the grip is on the weapon bone
        self.assertAlmostEqual(mid[1], w.y, 4)
        self.assertAlmostEqual(mid[2] - 0.05, w.z, 4)          # held 5 cm below the middle of the staff

    # ---- weight tools
    def test_add_all_influences(self):
        m = self.bound()
        self.assertGreater(sf.add_all_influences(m, self.arm), 0)
        self.assertEqual(len(m.vertex_groups), len(HERO))

    def test_prune_to_four(self):
        m = self.bound()
        names = ["pelvis", "spine_0", "spine_1", "spine_2", "neck_0", "head"]
        skin_tools.write_weights(m, [{n: w for n, w in zip(names, (0.3, 0.25, 0.2, 0.1, 0.1, 0.0005))}], [0])
        self.assertEqual(len(weights_of(m)[0]), 6)
        st = skin_tools.prune_and_normalize(m, 4, 0.001)
        self.assertGreaterEqual(st["changed"], 1)
        w = weights_of(m)[0]
        self.assertEqual(len(w), 4)
        self.assertAlmostEqual(sum(w.values()), 1.0, 5)
        self.assertAlmostEqual(w["pelvis"], 0.3 / 0.85, 4)
        st = skin_tools.prune_small_weights(m, 0.4)
        self.assertEqual(st["vertices"], len(m.data.vertices))
        for d in weights_of(m):
            self.assertTrue(d)

    def test_mirror_weights_copies_left_to_right(self):
        m = self.bound()
        pts = points(m)
        left = [v for v, p in enumerate(pts) if p.x > 0.025]
        right = [v for v, p in enumerate(pts) if p.x < -0.025]
        self.assertTrue(left and right)
        skin_tools.write_weights(m, [{"pelvis": 1.0}] * len(right), right)
        self.assertEqual(skin_tools.mirror_weights(m, "L->R"), len([p for p in pts if p.x < -1e-4]))
        ws = weights_of(m)
        tops = [max(ws[v].items(), key=lambda t: t[1])[0] for v in right]
        self.assertFalse([t for t in tops if t.endswith("_L")], tops)
        self.assertGreater(sum(1 for t in tops if t.endswith("_R")), 3)
        for v in right:
            self.assertAlmostEqual(sum(ws[v].values()), 1.0, 4)

    def test_smooth_copy_paste_hammer_select_lock(self):
        m = self.bound()
        n = len(m.data.vertices)
        self.assertEqual(skin_tools.smooth_weights(m, [0, 1, 2], 1, 0.5), 3)
        for d in weights_of(m):
            self.assertAlmostEqual(sum(d.values()), 1.0, 4)
        w = weights_of(m)
        self.assertNotEqual(w[1], {})
        clip = skin_tools.copy_vertex_weights(m, [0, 1, 2])
        self.assertAlmostEqual(sum(clip.values()), 1.0, 5)
        skin_tools.paste_vertex_weights(m, [n - 1, n - 2])
        got = weights_of(m)[n - 1]
        for k, x in clip.items():
            self.assertAlmostEqual(got.get(k, 0.0), x, 4)
        # hammer: a spiky vertex takes its neighbours' weights
        skin_tools.write_weights(m, [{"head": 1.0}], [3])
        self.assertEqual(skin_tools.hammer_weights(m, [3]), 1)
        nb = weights_of(m)[4]
        self.assertEqual(set(weights_of(m)[3]), set(nb) | set(weights_of(m)[5]))
        ids = skin_tools.select_influenced(m, "pelvis", 0.01)
        self.assertTrue(ids)
        self.assertEqual(skin_tools.selected_vertices(m)[1], ids)
        skin_tools.lock_influence(m, "pelvis", True)
        self.assertTrue(dict(skin_tools.list_influences(m))["pelvis"])
        skin_tools.lock_influence(m, "pelvis", False)
        self.assertFalse(dict(skin_tools.list_influences(m))["pelvis"])

    def test_retarget_sums_and_fallback(self):
        bm = {k: v for k, v in BM.items() if k != "ValveBiped.Bip01_Spine"}        # spine unmapped
        pv, jmap, fb = skin_tools.compute_retargeted_weights(self.custom["meshes"][0], bm, self.arm)
        self.assertEqual(fb, ["ValveBiped.Bip01_Spine"])
        self.assertEqual(jmap["ValveBiped.Bip01_Spine"], "pelvis")
        sp = [i for i, r in enumerate(CUSTOM) if r[0] == "ValveBiped.Bip01_Spine"][0] * 3
        self.assertEqual(dict(pv[sp]), {"pelvis": 1.0})         # 0.7 spine (-> pelvis) + 0.3 pelvis
        sp1 = sp + 3                                             # Spine1: 0.7 spine_1 + 0.3 spine (-> pelvis)
        self.assertAlmostEqual(dict(pv[sp1])["pelvis"], 0.3, 5)
        self.assertAlmostEqual(dict(pv[sp1])["spine_1"], 0.7, 5)
        mesh = self.custom["meshes"][0]
        r = skin_tools.retarget_weights_by_bone_map(mesh, bm, self.arm)
        self.assertIs(groups.mesh_armature(mesh), self.arm)
        self.assertIn("pelvis", r["influences"])

    def test_bone_map_preset_and_transfer_closest(self):
        bm = skin_tools.load_bone_map("valvebiped_to_deadlock")
        self.assertEqual(bm["ValveBiped.Bip01_Pelvis"], "pelvis")
        self.assertEqual(bm["ValveBiped.Bip01_L_Toe0"], "ball_L")
        self.assertIn("valvebiped_to_deadlock", skin_tools.list_bone_maps())
        path = os.path.join(tempfile.mkdtemp(), "x.json")
        skin_tools.save_bone_map(path, {"a": "b"}, "test")
        self.assertEqual(skin_tools.load_bone_map(path), {"a": "b"})
        src = self.hero["meshes"][0]
        dup = src.copy()
        dup.data = src.data.copy()
        dup.vertex_groups.clear()
        bpy.context.scene.collection.objects.link(dup)
        skin_tools.transfer_weights_closest(src, dup)
        a, b = weights_of(src), weights_of(dup)
        for v in (0, 7, 30):
            self.assertEqual(set(a[v]), set(b[v]))
            for k in a[v]:
                self.assertAlmostEqual(a[v][k], b[v][k], 4)
        skin_tools.go_to_bind_pose(self.hero["armature"])

    # ---- display
    def test_helper_bones_toggle(self):
        helpers = display.classify_helper_joints(self.arm)        # nothing skinned to the fit armature yet
        for n in ("weapon_target_hand_L", "weapon", "arm_upper_L_TWIST"):
            self.assertIn(n, helpers)
        self.assertNotIn("pelvis", helpers)
        self.assertNotIn("hand_L", helpers)
        self.assertEqual(display.classify_helper_joints(self.hero["armature"]), [])   # every hero bone skins
        r = display.toggle_helper_bones(self.arm)
        self.assertTrue(r["hidden"])
        self.assertEqual(r["count"], len(helpers))
        coll = self.arm.data.collections["Helpers"]
        self.assertFalse(coll.is_visible)
        self.assertTrue(display.helper_state(self.arm))
        self.assertTrue(self.arm.data.bones["weapon"].hide)
        self.assertFalse(self.arm.data.bones["pelvis"].hide)
        r = display.toggle_helper_bones(self.arm)
        self.assertFalse(r["hidden"])
        self.assertFalse(display.helper_state(self.arm))
        self.assertFalse(self.arm.data.bones["weapon"].hide)


@unittest.skipUnless(os.path.isfile(os.path.join(NECRO, "necro_necro.dmx")), "necro assets missing")
class GravesFitTests(unittest.TestCase):
    def test_fit_skeleton_of_real_hero(self):
        from source2_tools.core.formats import dmx_model
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = dmx_model.load_scene(os.path.join(NECRO, "necro_necro.dmx"))
        res = importer.import_scene(sc, {"name": "necro_hero", "kind": "hero", "textures": False})
        fit = sf.create_fit_skeleton(res["collection"])
        arm = fit["armature"]
        self.assertEqual(fit["collection"].name, "necro_fit")
        self.assertEqual(sf.validate_fit_skeleton(arm, res["collection"]), [])
        out, _n = exporter.collect_skeleton(arm)
        hero_out, _n = exporter.collect_skeleton(res["armature"])
        self.assertEqual([b.name for b in out.bones], [b.name for b in hero_out.bones])
        self.assertEqual([b.parent for b in out.bones], [b.parent for b in hero_out.bones])
        self.assertEqual(sorted(b.name for b in out.bones), sorted(b.name for b in sc.skeleton.bones))
        # a small prop at the chest takes the hero's chest weights
        names = {rig.s2_name(b): b.name for b in arm.data.bones}
        chest = bpos(arm, names.get("spine_2", arm.data.bones[0].name))
        body = max(res["meshes"], key=lambda m: len(m.data.vertices))
        near = min(points(body), key=lambda p: (p - chest).length)
        c = cube("chest_prop", near, 0.01)
        m = sf.bind_to_fit([c], arm, "hero_transfer", None, res["collection"])["meshes"][0]
        for d in weights_of(m):
            self.assertTrue(d)
            self.assertAlmostEqual(sum(d.values()), 1.0, 4)
        h = display.toggle_helper_bones(res["armature"])
        self.assertIn("count", h)
