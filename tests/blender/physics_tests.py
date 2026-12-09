"""Physics bones on the fit skeleton: detection from the model's rig, validation, vmdl nodes, keep-proportions."""
import os
import unittest

import bpy
from mathutils import Vector

from source2_tools.bl import exporter, groups, hero_workflow as hw, physics, rig, skeleton_fit as sf
from source2_tools.core import proportions
from source2_tools.core.formats import kv3
from source2_tools.core.pipeline import vmdl

from workflow_tests import GRAVES, graves_workspace, remove_workspace, reset

BODY = {"hips": "pelvis", "chest": "spine_1", "head": "head", "thigh.L": "leg_upper_L", "thigh.R": "leg_upper_R"}


def custom_rig():
    """A small skinned model with a three-bone hair chain and a skirt hub."""
    arm = bpy.data.objects.new("model_arm", bpy.data.armatures.new("model_arm"))
    col = groups.new_group("model_custom", "custom")
    col.objects.link(arm)
    rows = [("hips", None, (0, 0, 1.0)), ("chest", "hips", (0, 0, 1.3)), ("head", "chest", (0, 0, 1.6)),
            ("thigh.L", "hips", (0.1, 0, 0.95)), ("thigh.R", "hips", (-0.1, 0, 0.95)),
            ("hair_1", "head", (0, 0.1, 1.7)), ("hair_2", "hair_1", (0, 0.12, 1.55)),
            ("hair_3", "hair_2", (0, 0.12, 1.4)), ("skirt_parent", "hips", (0, 0, 1.0))]
    with rig.edit_mode(arm) as ebs:
        for name, parent, head in rows:
            eb = ebs.new(name)
            eb.head = head
            eb.tail = (head[0], head[1], head[2] - 0.1)
            if parent:
                eb.parent = ebs[parent]
    me = bpy.data.meshes.new("model")
    verts = [(0, 0, 1.0), (0, 0, 1.3), (0, 0, 1.6), (0, 0.1, 1.7), (0, 0.12, 1.55), (0, 0.12, 1.4)]
    me.from_pydata(verts, [], [(0, 1, 2), (3, 4, 5)])
    obj = bpy.data.objects.new("model", me)
    col.objects.link(obj)
    for vi, bone in enumerate(("hips", "chest", "head", "hair_1", "hair_2", "hair_3")):
        obj.vertex_groups.new(name=bone).add([vi], 1.0, "REPLACE")
    obj.modifiers.new("Armature", "ARMATURE").object = arm
    obj.parent = arm
    return col, arm, obj


@unittest.skipUnless(os.path.isfile(os.path.join(GRAVES, "models", "heroes_wip", "necro", "necro.vmdl")),
                     "Graves assets missing")
class PhysicsTests(unittest.TestCase):
    def setUp(self):
        reset()
        self.ws = graves_workspace()
        self.hero = hw.import_hero("necro", self.ws)["group"]
        self.custom, self.carm, self.mesh = custom_rig()
        groups.copy_hero_info(self.hero, self.custom)

    def tearDown(self):
        remove_workspace(self.ws)

    def test_swap_keeps_the_models_chains(self):
        res = hw.swap(self.custom, self.hero, bone_map=BODY, scale_model=False)
        fit = res["fit"]
        chains = physics.chains_of(fit)
        self.assertEqual([(c.name, c.kind) for c in chains], [("hair_1", "hair")])
        self.assertEqual([j.name for j in chains[0].joints], ["hair_1", "hair_2", "hair_3", "hair_3_end"])
        self.assertEqual([j.simulate for j in chains[0].joints], [False, True, True, True])
        self.assertEqual(rig.s2_name(fit.data.bones["hair_1"].parent), "head")
        self.assertEqual(sf.validate_fit_skeleton(fit, self.hero), [])
        bound = res["meshes"][0]
        self.assertIn("hair_2", [g.name for g in bound.vertex_groups])
        errors = [m for s, m, _c in hw.validate_swap(res["group"]) if s == "error"]
        self.assertFalse([m for m in errors if "influence" in m or "skeleton" in m.lower()])

        doc = kv3.Document({"rootNode": {"_class": "RootNode", "children": []}})
        out = physics.write_vmdl(doc, fit, res["meshes"])
        self.assertEqual((out["chains"], out["bones"]), (1, 4))
        self.assertEqual(vmdl.list_physics(doc)["chains"], ["hair_1"])

    def test_unmarked_extra_bone_is_an_error(self):
        fit = hw.swap(self.custom, self.hero, bone_map=BODY, scale_model=False)["fit"]
        del fit.data.bones["hair_1"][physics.PROP_EXTRA]
        self.assertTrue(any("hair_1" in e for e in sf.validate_fit_skeleton(fit, self.hero)))

    def test_add_tag_and_remove_chains(self):
        res = hw.swap(self.custom, self.hero, bone_map=BODY, scale_model=False, physics=False)
        fit = res["fit"]
        head = next(b.name for b in fit.data.bones if rig.s2_name(b) == "head")
        made = physics.add_chain(fit, head, 2, "ribbon", meshes=res["meshes"])
        self.assertEqual(len(made), 3)
        self.assertEqual(physics.summary(fit), [(made[0], "ribbon", 2, 2)])
        physics.tag_chain(fit, made[:2], "hair")
        self.assertEqual(fit.data.bones[made[0]][physics.PROP_KIND], "hair")
        with self.assertRaises(physics.PhysicsError):
            physics.tag_chain(fit, [head], "hair")
        self.assertEqual(physics.remove_chains(fit), 3)
        self.assertEqual(physics.extra_bones(fit), [])

    def test_add_chain_length(self):
        res = hw.swap(self.custom, self.hero, bone_map=BODY, scale_model=False, physics=False)
        fit, meshes = res["fit"], res["meshes"]
        head = next(b.name for b in fit.data.bones if rig.s2_name(b) == "head")
        bones = fit.data.bones

        def span(made):
            return (bones[made[-1]].head_local - bones[made[0]].head_local).length

        height = physics.model_height(fit, meshes)
        hair = physics.add_chain(fit, head, 3, "hair", meshes=meshes)
        self.assertAlmostEqual(span(hair), physics.chain_length("hair", height), places=4)
        coat = physics.add_chain(fit, head, 3, "coat", meshes=meshes)
        self.assertGreater(span(coat), span(hair))
        fixed = physics.add_chain(fit, head, 2, "ribbon", length=0.25)
        self.assertAlmostEqual(span(fixed), 0.5, places=4)
        start, tip = Vector((0.0, 0.3, 1.5)), Vector((0.0, 0.9, 1.1))
        aimed = physics.add_chain(fit, head, 4, "tail", start=start, tip=tip)
        self.assertLess((bones[aimed[0]].head_local - start).length, 1e-4)
        self.assertLess((bones[aimed[-1]].head_local - tip).length, 1e-4)

    def test_keep_proportions_export(self):
        res = hw.swap(self.custom, self.hero, bone_map=BODY, scale_model=False)
        scene = exporter.export_scene(res["meshes"])
        extra = {rig.s2_name(b) for b in physics.extra_bones(res["fit"])}
        hero = hw.hero_skeleton(self.hero)
        twins = proportions.keep_proportions(scene, hero, extra)
        self.assertIn("head", [t.source for t in twins])
        names = [b.name for b in scene.skeleton.bones]
        self.assertEqual(names[:len(hero.bones)], [b.name for b in hero.bones])
        self.assertEqual(names[scene.skeleton.bones[names.index("hair_1")].parent], "head_fit")
        self.assertEqual(scene.validate(), [])
