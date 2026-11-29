"""bl.validate: every pre-export check, component selection and formatting."""
import os
import sys
import unittest

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from foundation_tests import synth_scene  # noqa: E402

from source2_tools.bl import importer, validate  # noqa: E402

HERO = ["pelvis", "spine_0", "head", "thigh_L", "weapon"]


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def errors(issues):
    return [m for s, m, _c in issues if s == validate.ERROR]


def warnings(issues):
    return [m for s, m, _c in issues if s == validate.WARNING]


class ValidateTests(unittest.TestCase):
    def setUp(self):
        reset()
        self.res = importer.import_scene(synth_scene(), {"name": "synth", "kind": "swap"})
        self.mesh = self.res["meshes"][0]
        self.arm = self.res["armature"]

    def test_clean_mesh_has_no_errors(self):
        issues = validate.validate_meshes([self.mesh], HERO)
        self.assertFalse(validate.has_errors(issues), validate.format_issues(issues))
        self.assertTrue(any(s == validate.INFO and "5 verts" in m for s, m, _c in issues))
        self.assertIn("[INFO]", validate.format_issues(issues))

    def test_hero_skeleton_check(self):
        issues = validate.validate_meshes([self.mesh], ["pelvis", "spine_0"])
        msgs = errors(issues)
        self.assertTrue(any("not in the hero skeleton" in m for m in msgs), msgs)
        bad = [i for i in issues if "not in the hero skeleton" in i[1]][0]
        self.assertEqual(sorted(c[2] for c in bad[2]), ["head", "thigh_L"])
        self.assertEqual(validate.select_components(bad[2]), 2)
        pb = self.arm.pose.bones["head"]
        self.assertTrue(pb.select if hasattr(pb, "select") else self.arm.data.bones["head"].select)
        # every accepted hero description
        from source2_tools.core import scene as S
        self.assertFalse(errors(validate.validate_meshes([self.mesh], {"bones": [{"name": n} for n in HERO]})))
        self.assertFalse(errors(validate.validate_meshes([self.mesh], S.Skeleton([S.Bone(n, -1) for n in HERO]))))
        self.assertFalse(errors(validate.validate_meshes([self.mesh], self.arm)))
        self.assertIsNone(validate.load_hero_bone_names(None))

    def test_renamed_and_duplicate_bones(self):
        self.arm.data.bones["head"].name = "my_head"
        issues = validate.validate_meshes([self.mesh], HERO)
        self.assertFalse(errors(issues))                     # still exported as "head"
        self.assertTrue(any(s == validate.INFO and "renamed" in m for s, m, _c in issues))
        self.arm.data.bones["thigh_L"]["s2_name"] = "pelvis"
        self.assertTrue(any("more than one bone" in m for m in errors(validate.validate_meshes([self.mesh], HERO))))

    def test_too_many_influences_and_select(self):
        names = [b.name for b in self.arm.data.bones]
        for n in names:
            self.mesh.vertex_groups.get(n) or self.mesh.vertex_groups.new(name=n)
        for n in names:
            self.mesh.vertex_groups[n].add([2], 0.2, "REPLACE")
        issues = validate.validate_meshes([self.mesh], None, max_influences=4)
        bad = [i for i in issues if "more than 4 influences" in i[1]]
        self.assertTrue(bad, issues)
        self.assertEqual(bad[0][0], validate.ERROR)
        self.assertEqual(validate.select_components(bad[0][2]), 1)
        self.assertEqual([v.index for v in self.mesh.data.vertices if v.select], [2])
        self.assertTrue(self.mesh.select_get())

    def test_unweighted_and_unnormalized(self):
        vg = self.mesh.vertex_groups
        for g in vg:
            g.remove([4])                                    # vertex 4 loses every weight
        vg["pelvis"].add([0], 0.5, "REPLACE")                # vertex 0: total 0.5
        issues = validate.validate_meshes([self.mesh], HERO)
        self.assertTrue(any("1 vertices have no weights" in m for m in errors(issues)), issues)
        self.assertTrue(any("unnormalized" in m for m in warnings(issues)), issues)
        stray = self.mesh.vertex_groups.new(name="not_a_bone")
        stray.add([1], 1.0, "REPLACE")
        self.assertTrue(any("not bones of" in m for m in warnings(validate.validate_meshes([self.mesh], HERO))))

    def test_unskinned_no_uv_no_material(self):
        me = bpy.data.meshes.new("cube")
        me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        cube = bpy.data.objects.new("cube", me)
        bpy.context.scene.collection.objects.link(cube)
        issues = validate.validate_meshes([cube], None)
        msgs = errors(issues)
        self.assertTrue(any("not bound to an armature" in m for m in msgs), msgs)
        self.assertTrue(any("no UVs" in m for m in msgs), msgs)
        self.assertTrue(any("1 faces have no material" in m for m in msgs), msgs)

    def test_non_vmat_material_and_default_material(self):
        self.res["materials"][0]["s2_material_path"] = "materials/old.vmt"
        issues = validate.validate_meshes([self.mesh], HERO)
        self.assertTrue(any(".vmat" in m for m in errors(issues)), issues)
        mat = bpy.data.materials.new("Material")
        self.mesh.data.materials.clear()
        self.mesh.data.materials.append(mat)
        self.mesh.data.polygons.foreach_set("material_index", [0] * len(self.mesh.data.polygons))
        self.assertTrue(any("default material" in m for m in warnings(validate.validate_meshes([self.mesh], HERO))))

    def test_topology(self):
        me = bpy.data.meshes.new("fan")
        # three faces sharing edge 0-1 (non-manifold edge) + a duplicate face (lamina)
        me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)], [],
                       [(0, 1, 2), (1, 0, 3), (0, 1, 4)])
        obj = bpy.data.objects.new("fan", me)
        bpy.context.scene.collection.objects.link(obj)
        issues = validate.validate_meshes([obj], None)
        self.assertTrue(any("non-manifold edges" in m for m in warnings(issues)), issues)
        self.assertFalse([m for m in errors(issues) if "non-manifold" in m], issues)
        me2 = bpy.data.meshes.new("lam")
        me2.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2), (2, 1, 0)])
        lam = bpy.data.objects.new("lam", me2)
        bpy.context.scene.collection.objects.link(lam)
        issues = validate.validate_meshes([lam], None)
        lw = [i for i in issues if "lamina" in i[1]]
        self.assertTrue(lw and lw[0][0] == validate.WARNING, issues)
        self.assertEqual(validate.select_components(lw[0][2]), 2)

    def test_open_borders_are_fine_but_bowties_are_not(self):
        def obj(name, verts, faces):
            me = bpy.data.meshes.new(name)
            me.from_pydata(verts, [], faces)
            o = bpy.data.objects.new(name, me)
            bpy.context.scene.collection.objects.link(o)
            return o
        # an open grid (like a head mesh with a neck opening): border vertices are not a problem
        grid = obj("grid", [(x, y, 0) for y in range(3) for x in range(3)],
                   [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)])
        issues = validate.validate_meshes([grid], None)
        self.assertFalse([m for _s, m, _c in issues if "non-manifold" in m], issues)
        # two triangles touching at one vertex only (bowtie): that vertex is flagged
        bow = obj("bow", [(0, 0, 0), (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0)], [(0, 1, 2), (0, 3, 4)])
        issues = validate.validate_meshes([bow], None)
        self.assertTrue(any("1 non-manifold vertices" in m for m in warnings(issues)), issues)

    def test_not_at_bind_pose(self):
        self.arm.pose.bones["head"].location = (0.0, 0.1, 0.0)
        issues = validate.validate_meshes([self.mesh], HERO)
        self.assertTrue(any("not at the bind pose" in m for m in warnings(issues)))
        self.arm.pose.bones["head"].location = (0.0, 0.0, 0.0)
        self.assertFalse(any("bind pose" in m for m in warnings(validate.validate_meshes([self.mesh], HERO))))

    def test_selection_and_scene_scope(self):
        for o in bpy.context.view_layer.objects:
            o.select_set(False)
        issues = validate.validate_meshes(None, HERO)
        self.assertEqual(errors(issues), ["Nothing to validate: select a mesh."])
        self.assertTrue(validate.has_errors(issues))
        issues = validate.validate_meshes(None, HERO, selection=False)
        self.assertFalse(validate.has_errors(issues))
        self.mesh.select_set(True)
        self.assertFalse(validate.has_errors(validate.validate_meshes(None, HERO)))
