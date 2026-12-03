import tempfile
import unittest
from pathlib import Path

import bpy
from mathutils import Quaternion

from source2_tools.bl import shader_preview
from source2_tools.bl import materials_export, textures


class ShaderPreviewTest(unittest.TestCase):
    def test_stock_maps_and_artist_overrides(self):
        source = bpy.data.materials.new("Stock skin")
        owned = [source]
        try:
            with tempfile.TemporaryDirectory() as folder:
                vmat = Path(folder) / "skin.vmat"
                vmat.write_text(
                    '"TextureRoughness1" "[0.25 0.25 0.25 0]"\n'
                    '"TextureMetalness1" "[0.8 0.8 0.8 0]"\n'
                    '"TextureNprTramsissiveColor1" "[0.1 0.2 0.3 0]"\n'
                    '"F_SELF_ILLUM" "1"\n"TextureSelfIllumMask1" "[1 1 1 0]"\n'
                    '"g_vSelfIllumTint1" "[0.5 1 0.2 0]"\n"g_flSelfIllumScale1" "2"\n')
                source[textures.PROP_HERO_VMAT] = str(vmat)
                source[textures.PROP_HERO_TEX_ROOT] = folder
                source["s2_roughness"] = 0.6
                settings, _ = materials_export.material_from_shader(source)
                mat = shader_preview._material(source, settings, owned)
                nodes = mat.node_tree.nodes
                shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
                self.assertFalse(any(n.type == "GROUP" for n in nodes))
                self.assertAlmostEqual(shader.inputs["Roughness"].default_value, 0.6)
                self.assertAlmostEqual(shader.inputs["Metallic"].default_value, 0.8)
                self.assertAlmostEqual(nodes["Painted shadows"].inputs[2].default_value[1], 0.2)
                self.assertTrue(shader.inputs["Emission Color"].is_linked)
                self.assertAlmostEqual(nodes["Self illumination tint"].inputs[1].default_value[2], 0.2)
                self.assertEqual(nodes["Self illumination strength"].inputs[1].default_value, 2)
        finally:
            bpy.data.batch_remove(owned)

    def test_render_preserves_source_and_releases_studio(self):
        bpy.ops.mesh.primitive_uv_sphere_add()
        obj = bpy.context.object
        mat = bpy.data.materials.new("Preview test skin")
        obj.data.materials.append(mat)
        mat.use_nodes = True
        mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.1, 0.05, 1)
        obj.scale = (1, 2, 1)
        bpy.context.view_layer.update()
        collections = ("scenes", "objects", "meshes", "materials", "worlds", "cameras", "lights", "node_groups")
        def counts():
            return [len(getattr(bpy.data, name)) for name in collections]
        before = counts()
        try:
            image, notes = shader_preview.render(bpy.context, [obj], Quaternion())
            self.assertEqual(counts(), before)
            self.assertEqual(obj.material_slots[0].material, mat)
            try:
                self.assertIsNotNone(image.packed_file)
                self.assertEqual(tuple(image.size), (640, 640))
                center = (320 * 640 + 320) * 4
                self.assertGreater(image.pixels[center], image.pixels[center + 2])
            finally:
                bpy.data.images.remove(image)
            obj.data.materials.clear()
            with self.assertRaisesRegex(ValueError, "assigned material"):
                shader_preview.render(bpy.context, [obj], Quaternion())
            self.assertEqual(counts(), before)
        finally:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)
            bpy.data.materials.remove(mat)
