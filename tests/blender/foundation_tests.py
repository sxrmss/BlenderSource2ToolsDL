"""Space conversion, bone frames, import and export round trips."""
import math
import os
import unittest

import bpy
from mathutils import Quaternion, Vector

from source2_tools.bl import convert, exporter, groups, importer, rig
from source2_tools.core import scene as S

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NECRO = os.path.join(ROOT, "assets", "graves_original", "models", "heroes_wip", "necro")


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def q_axis(axis, deg):
    h = math.radians(deg) / 2
    s = math.sin(h)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(h))


def synth_scene():
    """Pelvis -> spine -> head, pelvis -> thigh_L; one quad skinned across them with two UV sets."""
    sk = S.Skeleton([
        S.Bone("pelvis", -1, (0.0, 0.0, 40.0), q_axis((0, 0, 1), 15)),
        S.Bone("spine_0", 0, (0.0, 0.0, 10.0), q_axis((1, 0, 0), 20)),
        S.Bone("head", 1, (2.0, 0.0, 15.0), q_axis((0, 1, 0), -30)),
        S.Bone("thigh_L", 0, (0.0, 5.0, -3.0), q_axis((1, 0, 0), 180)),
        S.Bone("weapon", -1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
    ])
    m = S.Mesh("body", positions=[(0, -5, 30), (0, 5, 30), (0, 5, 60), (0, -5, 60), (3, 0, 45)],
               faces=[(0, 1, 2, 3), (0, 1, 4)], face_materials=[0, 1])
    m.normals = [(1, 0, 0)] * 4 + [(0.6, 0, 0.8)] * 3
    m.uvs = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (1, 0), (0.5, 0.5)]
    m.extra_uvs = {"lightmap": [(0.25, 0.5)] * 7}
    m.weights = [[(0, 1.0)], [(0, 0.5), (3, 0.5)], [(1, 0.7), (2, 0.3)], [(2, 1.0)], [(1, 1.0)]]
    sc = S.Scene(skeleton=sk, meshes=[m],
                 materials=[S.Material("skin", "models/x/skin.vmat"), S.Material("cloth", "models/x/cloth.vmat")])
    return sc


class ConvertTests(unittest.TestCase):
    def test_hero_faces_front_view(self):
        self.assertEqual(convert.dir_to_bl((1, 0, 0)), (0, -1, 0))   # Source forward -> Blender -Y
        self.assertEqual(convert.dir_to_bl((0, 1, 0)), (1, 0, 0))    # Source left -> Blender +X
        p = (12.0, -3.5, 70.0)
        for a, b in zip(convert.pos_to_source(convert.pos_to_bl(p)), p):
            self.assertAlmostEqual(a, b, places=9)

    def test_quaternion_matches_vector_rotation(self):
        q = S.quat_normalize((0.2, -0.4, 0.1, 0.85))
        v = (3.0, -1.0, 2.0)
        want = convert.dir_to_bl(S.quat_rotate(q, v))
        got = convert.quat_to_bl(q) @ Vector(convert.dir_to_bl(v))
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, places=6)
        back = convert.quat_to_source(convert.quat_to_bl(q))
        for a, b in zip(back, q):
            self.assertAlmostEqual(a, b, places=6)   # mathutils is single precision

    def test_matrix_round_trip(self):
        pos, q = (5.0, 6.0, -7.0), S.quat_normalize((0.1, 0.7, -0.2, 0.6))
        p2, q2 = convert.matrix_to_source(convert.matrix_from_source(pos, q))
        for a, b in zip(p2, pos):
            self.assertAlmostEqual(a, b, places=6)
        self.assertGreater(abs(sum(a * b for a, b in zip(q2, q))), 1 - 1e-9)


class RoundTripTests(unittest.TestCase):
    def setUp(self):
        reset()

    def _compare_skeletons(self, a, b, tol=1e-4):
        self.assertEqual([x.name for x in a.bones], [x.name for x in b.bones])
        self.assertEqual([x.parent for x in a.bones], [x.parent for x in b.bones])
        for x, y in zip(a.bones, b.bones):
            for u, v in zip(x.position, y.position):
                self.assertAlmostEqual(u, v, delta=tol, msg=x.name)
            dot = abs(sum(u * v for u, v in zip(S.quat_normalize(x.rotation), S.quat_normalize(y.rotation))))
            self.assertGreater(dot, 1 - 1e-6, x.name)

    def test_skeleton_and_mesh_round_trip(self):
        sc = synth_scene()
        res = importer.import_scene(sc, {"name": "synth", "kind": "hero"})
        self.assertEqual(groups.kind_of(res["collection"]), "hero")
        out = exporter.export_scene(res["meshes"])
        self._compare_skeletons(sc.skeleton, out.skeleton)
        m = out.meshes[0]
        self.assertEqual(len(m.faces), 3)                        # quad -> 2 triangles
        self.assertEqual(len(m.positions), 5)
        for a, b in zip(m.positions, sc.meshes[0].positions):
            for u, v in zip(a, b):
                self.assertAlmostEqual(u, v, places=4)
        self.assertEqual(sorted(x.name for x in out.materials), ["cloth", "skin"])
        self.assertEqual({x.name: x.path for x in out.materials}["skin"], "models/x/skin.vmat")
        self.assertEqual(len(m.normals), 9)
        self.assertAlmostEqual(m.normals[0][0], 1.0, places=4)
        self.assertEqual(list(m.extra_uvs), ["lightmap"])
        names = [b.name for b in out.skeleton.bones]
        w = {names[b]: x for b, x in m.weights[2]}
        self.assertAlmostEqual(w["spine_0"], 0.7, places=4)
        self.assertAlmostEqual(w["head"], 0.3, places=4)

    def test_bones_point_at_their_main_child(self):
        res = importer.import_scene(synth_scene(), {"name": "synth"})
        bones = res["armature"].data.bones
        pelvis, spine = bones["pelvis"], bones["spine_0"]
        d = (spine.head_local - pelvis.head_local).normalized()
        self.assertGreater((pelvis.tail_local - pelvis.head_local).normalized().dot(d), 0.999)
        self.assertGreater(bones["weapon"].length, 0.0)          # zero-length bones are never created
        f = rig.frame_of(bones["head"])
        world = S.Skeleton(synth_scene().skeleton.bones).world_transforms()[2]
        for a, b in zip(f.translation, convert.pos_to_bl(world[0])):
            self.assertAlmostEqual(a, b, places=5)

    def test_skinning_follows_pose(self):
        res = importer.import_scene(synth_scene(), {"name": "synth"})
        arm, obj = res["armature"], res["meshes"][0]
        pb = arm.pose.bones["head"]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((0, 0, 1), math.radians(90))
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg).to_mesh()
        moved = (ev.vertices[3].co - obj.data.vertices[3].co).length
        still = (ev.vertices[0].co - obj.data.vertices[0].co).length
        obj.evaluated_get(dg).to_mesh_clear()
        self.assertGreater(moved, 0.01)
        self.assertLess(still, 1e-6)

    def test_merge_adds_missing_bones(self):
        sc = synth_scene()
        res = importer.import_scene(sc, {"name": "synth", "kind": "hero"})
        more = S.Scene(skeleton=S.Skeleton([S.Bone("pelvis", -1, (0, 0, 40)), S.Bone("tail_0", 0, (-4, 0, 0))]),
                       meshes=[S.Mesh("tail", positions=[(-4, 0, 40), (-8, 0, 40), (-6, 1, 41)],
                                      faces=[(0, 1, 2)], weights=[[(1, 1.0)]] * 3)])
        r2 = importer.import_scene(more, {"merge_into": res["armature"], "collection": res["collection"]})
        self.assertIs(r2["armature"], res["armature"])
        self.assertIn("tail_0", res["armature"].data.bones)
        self.assertEqual(res["armature"].data.bones["tail_0"].parent.name, "pelvis")
        self.assertEqual(len(res["armature"].data.bones), 6)

    @unittest.skipUnless(os.path.isfile(os.path.join(NECRO, "necro_hull.dmx")), "necro assets missing")
    def test_hero_dmx_round_trip(self):
        from source2_tools.core.formats import dmx_model
        sc = dmx_model.load_scene(os.path.join(NECRO, "necro_hull.dmx"))
        res = importer.import_scene(sc, {"name": "necro_hero", "kind": "hero", "textures": False})
        out = exporter.export_scene(res["meshes"])
        self._compare_skeletons(sc.skeleton, out.skeleton, tol=2e-3)
        src = sc.meshes[0]
        dst = next(m for m in out.meshes if m.name == src.name)
        self.assertEqual(len(dst.positions), len(src.positions))
        err = max(abs(a - b) for p, q in zip(src.positions, dst.positions) for a, b in zip(p, q))
        self.assertLess(err, 1e-3)
        names_src = [b.name for b in sc.skeleton.bones]
        names_dst = [b.name for b in out.skeleton.bones]
        for v in range(0, len(src.weights), max(1, len(src.weights) // 200)):
            a = {names_src[b]: w for b, w in src.weights[v] if w > 1e-4}
            b = {names_dst[b]: w for b, w in dst.weights[v]}
            self.assertEqual(set(a), set(b), v)
            for k in a:
                self.assertAlmostEqual(a[k], b[k], delta=2e-3)
