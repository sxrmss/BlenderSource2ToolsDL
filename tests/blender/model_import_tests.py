"""Loading FBX / OBJ / glTF / .blend models into the scene format (world space, props, textures, cleanup)."""
import os
import shutil
import tempfile
import unittest

import bpy
from mathutils import Matrix

from source2_tools.bl import model_import


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _png(path, size=4):
    img = bpy.data.images.new("tmp_png", size, size)
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def _cube(name, size, loc):
    me = bpy.data.meshes.new(name)
    s = size / 2.0
    v = [(x * s, y * s, z * s) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(v, [], f)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    return o


def _make_model(folder):
    """Armature object scaled x0.01 (bones 100 units long -> 1 m), a skinned body, an unskinned staff near the
    right hand and a texture whose stored path is on someone else's computer."""
    arm = bpy.data.armatures.new("rig")
    ao = bpy.data.objects.new("rig", arm)
    bpy.context.scene.collection.objects.link(ao)
    ao.scale = (0.01, 0.01, 0.01)
    bpy.context.view_layer.objects.active = ao
    bpy.ops.object.mode_set(mode="EDIT")
    hips = arm.edit_bones.new("spine")
    hips.head, hips.tail = (0, 0, 100), (0, 0, 150)
    head = arm.edit_bones.new("head")
    head.head, head.tail, head.parent = (0, 0, 150), (0, 0, 180), hips
    detail = arm.edit_bones.new("spine.001")
    detail.head, detail.tail, detail.parent = (0, 0, 120), (0, 0, 140), hips
    hand = arm.edit_bones.new("hand.R")
    hand.head, hand.tail, hand.parent = (-60, 0, 140), (-80, 0, 140), hips
    bpy.ops.object.mode_set(mode="OBJECT")
    body = _cube("body", 0.6, (0, 0, 1.4))
    vg = body.vertex_groups.new(name="spine")
    vg.add(list(range(8)), 1.0, "REPLACE")
    body.parent = ao
    body.matrix_parent_inverse = ao.matrix_world.inverted()
    md = body.modifiers.new("Armature", "ARMATURE")
    md.object = ao
    staff = _cube("staff", 0.1, (-0.75, 0, 1.4))
    tex_dir = os.path.join(folder, "textures")
    os.makedirs(tex_dir)
    _png(os.path.join(tex_dir, "palette.png"))
    mat = bpy.data.materials.new("pal_mat")
    bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(os.path.join(tex_dir, "palette.png"))
    mat.node_tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    body.data.materials.append(mat)
    staff.data.materials.append(mat)
    path = os.path.join(folder, "model.fbx")
    bpy.ops.export_scene.fbx(filepath=path, use_selection=False, add_leaf_bones=False, path_mode="ABSOLUTE")
    # the FBX now points at palette.png in tex_dir; move it so the stored path is dead, like a downloaded model
    moved = os.path.join(folder, "palette.png")
    shutil.move(os.path.join(tex_dir, "palette.png"), moved)
    os.rmdir(tex_dir)
    return path, moved


class ModelImportTests(unittest.TestCase):
    def test_converted_texture_requires_a_unique_match(self):
        with tempfile.TemporaryDirectory() as folder:
            src = os.path.join(folder, "model.fbx")
            png = os.path.join(folder, "body.tga.png")
            open(png, "wb").close()
            self.assertEqual(os.path.normcase(model_import.find_image("body.tga", src)), os.path.normcase(png))
            open(os.path.join(folder, "body.tga.jpg"), "wb").close()
            self.assertEqual(model_import.find_image("body.tga", src), "")

    def setUp(self):
        reset()
        self.tmp = tempfile.mkdtemp(prefix="s2_fbx_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fbx_scene_import(self):
        path, moved = _make_model(self.tmp)
        reset()
        hero_arm = bpy.data.objects.new("hero", bpy.data.armatures.new("hero"))   # unrelated object in the scene
        bpy.context.scene.collection.objects.link(hero_arm)
        n_objects = len(bpy.data.objects)
        msgs = []
        sc = model_import.load_scene(path, log=msgs.append)
        names = [b.name for b in sc.skeleton.bones]
        self.assertEqual(sorted(names), sorted(["spine", "spine.001", "head", "hand.R"]))
        hand = sc.skeleton.world_transforms()[names.index("hand.R")][0]
        spine = sc.skeleton.world_transforms()[names.index("spine")][0]
        self.assertAlmostEqual(spine[2], 100 / 2.54, delta=0.5)     # x0.01 object scale kept: 1 m up = 39 in
        self.assertGreater(abs(hand[1] - spine[1]), 10.0)
        staff = next(m for m in sc.meshes if m.name.startswith("staff"))
        self.assertTrue(staff.weights and all(staff.weights))
        self.assertEqual({names[b] for vw in staff.weights for b, _w in vw}, {"hand.R"})
        self.assertTrue(any("staff" in t and "hand" in t for t in msgs), msgs)
        tex = [m.textures.get("color", "") for m in sc.materials]
        self.assertTrue(any(os.path.normcase(t) == os.path.normcase(moved) for t in tex), (tex, msgs))
        self.assertEqual(len(bpy.data.objects), n_objects, "temporary objects left behind")
        self.assertIn("hero", bpy.data.objects)
        self.assertFalse([c for c in bpy.data.collections if c.name.startswith("s2import")])

    def test_obj_without_skeleton(self):
        _cube("crate", 1.0, (0, 0, 0.5))
        path = os.path.join(self.tmp, "crate.obj")
        bpy.ops.wm.obj_export(filepath=path)
        reset()
        sc = model_import.load_scene(path)
        self.assertEqual(len(sc.skeleton.bones), 0)
        self.assertEqual(len(sc.meshes), 1)
        top = max(p[2] for p in sc.meshes[0].positions)
        self.assertAlmostEqual(top, 1.0 / 0.0254, delta=0.1)
        self.assertFalse(bpy.data.objects)

    def test_material_sidecar_requires_unique_color(self):
        tex = os.path.join(self.tmp, "textures")
        src = os.path.join(self.tmp, "source", "model.fbx")
        os.makedirs(os.path.dirname(src))
        os.makedirs(tex)
        color = os.path.join(tex, "Body_Base_color.png")
        _png(color)
        self.assertTrue(os.path.samefile(model_import._sidecar_color("Body", src), color))
        _png(os.path.join(tex, "Body_diffuse.png"))
        self.assertFalse(model_import._sidecar_color("Body", src))

    def test_unknown_extension(self):
        with self.assertRaises(ValueError):
            model_import.load_scene(os.path.join(self.tmp, "x.abc"))
        self.assertEqual(Matrix.Identity(4), Matrix.Identity(4))
