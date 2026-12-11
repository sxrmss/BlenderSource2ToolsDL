"""Cloth that collides with the body, and meshes that only show sometimes."""
import math
import os
import unittest

import bpy

from source2_tools.bl import groups, hero_workflow as hw, physics
from source2_tools.core.formats import kv3
from source2_tools.core.pipeline import vmdl

from physics_tests import BODY, custom_rig
from workflow_tests import GRAVES, graves_workspace, remove_workspace, reset


def head_ball(fit, mesh):
    """Give the test model a head: a ball of vertices around the head bone."""
    c = fit.data.bones["head"].head_local
    me = bpy.data.meshes.new("ball")
    pts = [(c.x + 0.1 * math.cos(a) * math.sin(b), c.y + 0.1 * math.sin(a) * math.sin(b), c.z + 0.1 * math.cos(b))
           for a in [k * math.pi / 6 for k in range(12)] for b in [k * math.pi / 6 for k in range(1, 6)]]
    me.from_pydata(pts, [], [(k, k + 1, k + 2) for k in range(len(pts) - 2)])
    o = bpy.data.objects.new("ball", me)
    groups.link(o, groups.group_of(mesh))
    o.vertex_groups.new(name="head").add(list(range(len(pts))), 1.0, "REPLACE")
    o.modifiers.new("Armature", "ARMATURE").object = fit
    o.parent = fit
    return o


@unittest.skipUnless(os.path.isfile(os.path.join(GRAVES, "models", "heroes_wip", "necro", "necro.vmdl")),
                     "Graves assets missing")
class BodyTests(unittest.TestCase):
    def setUp(self):
        reset()
        self.ws = graves_workspace()
        self.hero = hw.import_hero("necro", self.ws)["group"]
        custom, _a, _m = custom_rig()
        groups.copy_hero_info(self.hero, custom)
        r = hw.swap(custom, self.hero, bone_map=BODY, scale_model=False)
        self.fit, self.meshes = r["fit"], r["meshes"]
        self.meshes.append(head_ball(self.fit, self.meshes[0]))

    def tearDown(self):
        remove_workspace(self.ws)

    def _doc(self):
        return kv3.Document({"rootNode": {"_class": "RootNode", "children": []}})

    def test_the_head_gets_a_shape_inside_it(self):
        head = [s for s in physics.body_shapes(self.fit, self.meshes) if s[0] == "head"]
        self.assertEqual(len(head), 1)
        self.assertLess(head[0][3], 0.1 / 0.0254)
        self.assertGreater(head[0][3], 1.0)

    def test_hair_hits_the_head_only_when_asked(self):
        for body in (False, True):
            doc = self._doc()
            physics.write_vmdl(doc, self.fit, self.meshes, body=body)
            shapes = [n for n in kv3.walk(doc) if n.get("_class") == "ClothShapeCapsule"]
            joints = [j for n in kv3.walk(doc) if n.get("_class") == "ClothChain" for j in n["chain"]["joints"]]
            self.assertEqual(any(s["name"] == "head_bodyCapsule" for s in shapes), body)
            self.assertEqual(any(j["collision_layer_%d" % physics.HEAD] for j in joints if j["simulate"]), body)

    def test_a_joint_inside_the_head_is_left_alone(self):
        shapes = [("head", (0.0, 0.0, 0.0), (0.01, 0.0, 0.0), 100.0, 100.0, physics.HEAD)]
        self.assertFalse(any(h[physics.HEAD] for h in physics.body_hits(self.fit, shapes).values()))

    def test_wind(self):
        doc = self._doc()
        physics.write_vmdl(doc, self.fit, self.meshes, wind=6.0)
        self.assertTrue(any(n.get("_class") == "ClothEffectWind" for n in kv3.walk(doc)))
        self.assertIsNotNone(vmdl.find_list(doc, "GameDataList"))
