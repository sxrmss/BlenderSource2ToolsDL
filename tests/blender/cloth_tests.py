"""Cloth proxies on a swap: generated from skirt chains, or a mesh of the user's own."""
import math
import os
import unittest

import bpy

from source2_tools.bl import exporter, groups, hero_workflow as hw, physics, rig
from source2_tools.core import proportions
from source2_tools.core.formats import kv3
from source2_tools.core.pipeline import vmdl

from physics_tests import BODY, custom_rig
from workflow_tests import GRAVES, graves_workspace, remove_workspace, reset

N = 6


def add_skirt(arm, obj):
    """N skirt chains around the hips of the test rig, each carrying a strip of mesh."""
    with rig.edit_mode(arm) as ebs:
        for c in range(N):
            a = 2 * math.pi * c / N
            for r in range(3):
                eb = ebs.new("skirt_%d_%d" % (c, r))
                eb.head = (0.2 * math.cos(a), 0.2 * math.sin(a), 0.98 - 0.15 * r)
                eb.tail = (eb.head[0], eb.head[1], eb.head[2] - 0.15)
                eb.parent = ebs["hips" if r == 0 else "skirt_%d_%d" % (c, r - 1)]
    me = bpy.data.meshes.new("skirt")
    verts, faces = [], []
    for c in range(N):
        for r in range(4):
            a = 2 * math.pi * c / N
            verts.append((0.2 * math.cos(a), 0.2 * math.sin(a), 0.98 - 0.15 * r))
    for c in range(N):
        for r in range(3):
            faces.append((c * 4 + r, c * 4 + r + 1, (c + 1) % N * 4 + r + 1, (c + 1) % N * 4 + r))
    me.from_pydata(verts, [], faces)
    o = bpy.data.objects.new("skirt", me)
    groups.link(o, groups.group_of(obj))
    for c in range(N):
        for r in range(3):
            vg = o.vertex_groups.new(name="skirt_%d_%d" % (c, r))
            vg.add([c * 4 + r] + ([c * 4 + 3] if r == 2 else []), 1.0, "REPLACE")
    o.modifiers.new("Armature", "ARMATURE").object = arm
    o.parent = arm
    return o


@unittest.skipUnless(os.path.isfile(os.path.join(GRAVES, "models", "heroes_wip", "necro", "necro.vmdl")),
                     "Graves assets missing")
class ClothProxyTests(unittest.TestCase):
    def setUp(self):
        reset()
        self.ws = graves_workspace()
        self.hero = hw.import_hero("necro", self.ws)["group"]
        self.custom, arm, mesh = custom_rig()
        add_skirt(arm, mesh)
        groups.copy_hero_info(self.hero, self.custom)
        self.res = hw.swap(self.custom, self.hero, bone_map=BODY, scale_model=False, smooth_cloth=0)
        self.fit = self.res["fit"]

    def tearDown(self):
        remove_workspace(self.ws)

    def _skirts(self):
        return sorted(c.name for c in physics.chains_of(self.fit) if c.kind == "skirt")

    def test_skirt_chains_become_one_proxy(self):
        self.assertEqual(len(self._skirts()), N)
        scene = exporter.export_scene(self.res["meshes"])
        extra = {rig.s2_name(b) for b in physics.extra_bones(self.fit)}
        proportions.keep_proportions(scene, hw.hero_skeleton(self.hero), extra)
        (mesh, chains, back_solve), = physics.cloth_proxies(scene, self.fit)
        self.assertTrue(back_solve)
        self.assertEqual(sorted(chains), self._skirts())
        self.assertEqual(mesh.validate(), [])
        names = [b.name for b in scene.skeleton.bones]
        physical = {rig.s2_name(b) for b in physics.extra_bones(self.fit)}
        self.assertTrue(all(names[b] in physical for vw in mesh.weights for b, _w in vw))
        doc = kv3.Document({"rootNode": {"_class": "RootNode", "children": []}})
        physics.write_vmdl(doc, self.fit, self.res["meshes"], proxied=set(chains))
        self.assertEqual(vmdl.list_physics(doc)["chains"], ["hair_1"])

    def _own(self):
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.25, depth=0.45, end_fill_type="NOTHING",
                                            location=(0, 0, 0.75))
        o = bpy.context.active_object
        physics.set_proxy(o, True, hw.swap_meshes(self.res["group"]))
        groups.link(o, self.res["group"])
        return o

    def test_own_mesh_as_proxy(self):
        o = self._own()
        self.assertNotIn(o, hw.swap_meshes(self.res["group"]))
        self.assertIs(groups.mesh_armature(o), self.fit)
        scene = exporter.export_scene(hw.swap_meshes(self.res["group"]) + [o])
        own = [scene.meshes.pop()]
        got = physics.cloth_proxies(scene, self.fit, own)
        self.assertIs(got[0][0], own[0])
        self.assertTrue(got[0][1] and got[0][2])
        names = [b.name for b in scene.skeleton.bones]
        physical = {rig.s2_name(b) for b in physics.extra_bones(self.fit)}
        for e, vw in zip(own[0].vertex_floats["cloth_enable"], own[0].weights):
            self.assertTrue(e == 0.0 or all(names[b] in physical for b, _w in vw))
        left = {n for _m, names, _b in got[1:] for n in names}
        self.assertFalse(left & set(got[0][1]), "a chain is driven by one proxy only")
        physics.set_proxy(o, False)
        self.assertIn(o, hw.swap_meshes(self.res["group"]))

    def test_painted_maps_win_and_bind_keeps_the_proxy(self):
        o = self._own()
        vg = o.vertex_groups.new(name="cloth_enable")
        vg.add([0, 1, 2], 1.0, "REPLACE")
        scene = exporter.export_scene(hw.swap_meshes(self.res["group"]) + [o])
        mesh = scene.meshes[-1]
        physics.cloth_proxies(scene, self.fit, [mesh], generate=False)
        self.assertLessEqual(sum(mesh.vertex_floats["cloth_enable"]), 3.0)
        again = hw.swap(self.custom, self.hero, bone_map=BODY, scale_model=False)
        self.assertIn(o, again["meshes"])
        self.assertIs(groups.mesh_armature(o), again["fit"])

    def test_bones_called_cloth_are_not_cloth_maps(self):
        made = physics.add_chain(self.fit, "pelvis", 2, "cloth", meshes=self.res["meshes"])
        self.assertTrue(made[0].startswith("cloth_"))
        for name in (made[0], "cloth_enable"):
            o = self.res["meshes"][0]
            (o.vertex_groups.get(name) or o.vertex_groups.new(name=name)).add([0], 1.0, "REPLACE")
        scene = exporter.export_scene(self.res["meshes"])
        self.assertEqual({n for m in scene.meshes for n in m.vertex_floats}, {"cloth_enable"})
