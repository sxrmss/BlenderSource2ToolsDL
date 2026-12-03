"""Render a Deadlock material study from the evaluated pose and the build's VMAT inputs."""
import os
import re
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector

from . import importer, materials_export, textures


_PARAMETER = re.compile(r'^\s*"([^"]+)"\s+"([^"]+)"', re.M)


def _stock_inputs(mat):
    path = mat.get(textures.PROP_HERO_VMAT)
    root = mat.get(textures.PROP_HERO_TEX_ROOT)
    # Previously saved hero imports only stored the extracted albedo path.
    if not path:
        image = mat.get(textures.PROP_HERO_TEX)
        rel = mat.get(importer.MAT_PATH, "").replace("\\", "/").removesuffix("_c")
        if image and rel.endswith(".vmat"):
            candidate = Path(bpy.path.abspath(image)).with_name(Path(rel).name)
            if candidate.as_posix().lower().endswith("/" + rel.lower()):
                path = candidate
                root = candidate.parents[len(Path(rel).parts) - 1]
    if path and root and os.path.isfile(bpy.path.abspath(str(path))):
        with open(bpy.path.abspath(str(path)), encoding="utf-8-sig", errors="replace") as f:
            return dict(_PARAMETER.findall(f.read())), Path(bpy.path.abspath(str(root)))
    return {}, None


def _material(mat, settings, owned, has_vertex_colors=False):
    params, root = _stock_inputs(mat)
    overrides = materials_export.get_s2_settings(mat)
    preview = bpy.data.materials.new(settings.name + " (preview)")
    owned.append(preview)
    preview.use_nodes = True
    tree = preview.node_tree
    tree.nodes.clear()
    link = tree.links.new
    shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    inputs = shader.inputs

    def texture(path, data=False):
        image = bpy.data.images.load(str(path), check_existing=False)
        owned.append(image)
        if data:
            image.colorspace_settings.name = "Non-Color"
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        return node.outputs

    def parameter(key, socket, data=False):
        value = params.get(key)
        if not value:
            return
        rgb = textures._const_rgb(value)
        if rgb:
            socket.default_value = (*rgb, 1) if socket.type == "RGBA" else rgb[0]
        elif root and (root / value).is_file():
            link(texture(root / value, data)["Color"], socket)

    color = texture(settings.color) if settings.color else None
    base = (*(settings.color_value or (0.8, 0.8, 0.8))[:3], 1)
    # Narrow grazing-angle tint for the VMAT's solid outline mask.
    edge = tree.nodes.new("ShaderNodeMapRange")
    edge.clamp = True
    edge.inputs["From Min"].default_value = 0.90
    edge.inputs["To Max"].default_value = settings.outline_mask
    if overrides["s2_outline_strength"] is None:
        parameter("TextureNprOutlineMask1", edge.inputs["To Max"], True)
    facing = tree.nodes.new("ShaderNodeLayerWeight")
    link(facing.outputs["Facing"], edge.inputs["Value"])
    tint = tree.nodes.new("ShaderNodeMixRGB")
    tint.inputs[1].default_value = base
    tint.inputs[2].default_value = (*settings.outline_tint, 1)
    if overrides["s2_outline_tint"] is None:
        parameter("g_vSolidOutlineTint", tint.inputs[2])
    if color:
        link(color["Color"], tint.inputs[1])
    if has_vertex_colors and params.get("F_VERTEX_COLOR") == "1":
        vertex = tree.nodes.new("ShaderNodeVertexColor")
        vertex.layer_name = importer.HERO_COLOR_LAYER
        multiply = tree.nodes.new("ShaderNodeMixRGB")
        multiply.blend_type = "MULTIPLY"
        multiply.inputs[0].default_value = 1
        multiply.inputs[1].default_value = base
        if color:
            link(color["Color"], multiply.inputs[1])
        link(vertex.outputs["Color"], multiply.inputs[2])
        link(multiply.outputs[0], tint.inputs[1])
    link(edge.outputs["Result"], tint.inputs[0])
    # Sample studio illumination on a white diffuse surface. A soft threshold
    # controls where the VMAT's painted shadow colour appears on the albedo.
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (1, 1, 1, 1)
    if settings.normal or params.get("TextureNormal1"):
        normal = tree.nodes.new("ShaderNodeNormalMap")
        if settings.normal:
            link(texture(settings.normal, True)["Color"], normal.inputs["Color"])
        else:
            parameter("TextureNormal1", normal.inputs["Color"], True)
        link(normal.outputs[0], diffuse.inputs["Normal"])
        link(normal.outputs[0], inputs["Normal"])
    illumination = tree.nodes.new("ShaderNodeShaderToRGB")
    link(diffuse.outputs[0], illumination.inputs[0])
    shade = tree.nodes.new("ShaderNodeMapRange")
    shade.interpolation_type = "SMOOTHSTEP"
    shade.inputs["From Min"].default_value = 0.06
    shade.inputs["From Max"].default_value = 0.38
    shade.inputs["To Min"].default_value = 0.72
    shade.inputs["To Max"].default_value = 0
    link(illumination.outputs["Color"], shade.inputs["Value"])
    pigment = tree.nodes.new("ShaderNodeMixRGB")
    pigment.name = "Painted shadows"
    pigment.blend_type = "MULTIPLY"
    link(shade.outputs["Result"], pigment.inputs[0])
    link(tint.outputs[0], pigment.inputs[1])
    pigment.inputs[2].default_value = (0.32, 0.30, 0.36, 1)
    if params.get("TextureNprTramsissiveColor1"):
        parameter("TextureNprTramsissiveColor1", pigment.inputs[2])
    elif color and settings.shadow_from_color:
        link(color["Color"], pigment.inputs[2])
    occlusion = tree.nodes.new("ShaderNodeMixRGB")
    occlusion.blend_type = "MULTIPLY"
    occlusion.inputs[0].default_value = 1
    link(pigment.outputs[0], occlusion.inputs[1])
    occlusion.inputs[2].default_value = (1, 1, 1, 1)
    parameter("TextureAmbientOcclusion1", occlusion.inputs[2], True)
    link(occlusion.outputs[0], inputs["Base Color"])
    inputs["Roughness"].default_value = settings.roughness
    inputs["Metallic"].default_value = settings.metalness
    inputs["Specular IOR Level"].default_value = 0.20
    if overrides["s2_roughness"] is None:
        parameter("TextureRoughness1", inputs["Roughness"], True)
    if overrides["s2_metalness"] is None:
        parameter("TextureMetalness1", inputs["Metallic"], True)

    rim = tree.nodes.new("ShaderNodeMath")
    rim.operation = "MULTIPLY"
    link(facing.outputs["Facing"], rim.inputs[0])
    rim.inputs[1].default_value = settings.rim_light
    if overrides["s2_rim_light"] is None:
        parameter("TextureRimLightMask1", rim.inputs[1], True)
    glow = tree.nodes.new("ShaderNodeVectorMath")
    glow.operation = "SCALE"
    link(tint.outputs[0], glow.inputs[0])
    link(rim.outputs[0], glow.inputs["Scale"])
    radiance = glow.outputs["Vector"]
    if settings.self_illum or params.get("F_SELF_ILLUM") == "1":
        emissive = tree.nodes.new("ShaderNodeMixRGB")
        emissive.name = "Self illumination tint"
        emissive.blend_type = "MULTIPLY"
        emissive.inputs[1].default_value = (1, 1, 1, 1)
        link(tint.outputs[0], emissive.inputs[2])
        mask = tree.nodes.new("ShaderNodeMath")
        mask.name = "Self illumination strength"
        mask.operation = "MULTIPLY"
        mask.inputs[0].default_value = 1
        mask.inputs[1].default_value = 1
        if settings.self_illum:
            emissive.inputs[0].default_value = 1
            link(texture(settings.self_illum, True)["Color"], mask.inputs[0])
        else:
            parameter("TextureSelfIllumMask1", mask.inputs[0], True)
            parameter("g_vSelfIllumTint1", emissive.inputs[1])
            try:
                emissive.inputs[0].default_value = float(params.get("g_flSelfIllumAlbedoFactor1", 0))
                mask.inputs[1].default_value = float(params.get("g_flSelfIllumScale1", 1))
            except ValueError:
                pass
        emission = tree.nodes.new("ShaderNodeVectorMath")
        emission.operation = "SCALE"
        link(emissive.outputs[0], emission.inputs[0])
        link(mask.outputs[0], emission.inputs["Scale"])
        total = tree.nodes.new("ShaderNodeVectorMath")
        total.operation = "ADD"
        link(radiance, total.inputs[0])
        link(emission.outputs[0], total.inputs[1])
        radiance = total.outputs[0]
    link(radiance, inputs["Emission Color"])
    inputs["Emission Strength"].default_value = 1

    preview.use_backface_culling = not settings.double_sided
    if color and settings.alpha_test:
        clip = tree.nodes.new("ShaderNodeMath")
        clip.operation = "GREATER_THAN"
        clip.inputs[1].default_value = 0.5
        link(color["Alpha"], clip.inputs[0])
        link(clip.outputs[0], inputs["Alpha"])
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    link(shader.outputs["BSDF"], out.inputs["Surface"])
    return preview


def render(context, meshes, rotation):
    """Return a packed studio render and any material conversion warnings."""
    graph = context.evaluated_depsgraph_get()
    scene = bpy.data.scenes.new("Deadlock shader preview")
    owned = [scene]

    def place(name, data):
        obj = bpy.data.objects.new(name, data)
        owned.append(obj)
        scene.collection.objects.link(obj)
        return obj

    try:
        with tempfile.TemporaryDirectory(prefix="s2_preview_") as folder:
            materials = {}
            bounds = []
            warnings = []
            for source in meshes:
                evaluated = source.evaluated_get(graph)
                data = bpy.data.meshes.new_from_object(evaluated, depsgraph=graph)
                owned.append(data)
                if not data.polygons:
                    continue
                obj = place(source.name, data)
                obj.matrix_world = evaluated.matrix_world.copy()
                bounds.extend(obj.matrix_world @ Vector(p) for p in evaluated.bound_box)
                has_colors = importer.HERO_COLOR_LAYER in data.color_attributes
                for index, slot in enumerate(evaluated.material_slots):
                    mat = slot.material
                    if mat is None:
                        continue
                    key = (mat, has_colors)
                    if key not in materials:
                        settings, notes = materials_export.material_from_shader(mat, image_dir=folder)
                        warnings.extend(notes)
                        materials[key] = _material(mat, settings, owned, has_colors)
                    data.materials[index] = materials[key]
            if not materials:
                raise ValueError("The preview needs a mesh with faces and an assigned material.")

            center = Vector([(min(p[i] for p in bounds) + max(p[i] for p in bounds)) / 2 for i in range(3)])
            radius = max(0.001, max((p - center).length for p in bounds))
            camera = bpy.data.cameras.new("Preview camera")
            owned.append(camera)
            cam = place(camera.name, camera)
            cam.rotation_euler = rotation.to_euler()
            cam.location = center + rotation @ Vector((0, 0, 3 * radius))
            camera.type = "ORTHO"
            projected = [rotation.inverted() @ (p - center) for p in bounds]
            camera.ortho_scale = max(0.001, max(max(abs(p.x), abs(p.y)) for p in projected) * 2.15)
            camera.clip_start, camera.clip_end = radius * 0.01, radius * 6
            scene.camera = cam
            # A broad side light and camera-side fill preserve detail in dark cloth.
            for offset, intensity in (((-3, 4, 2), 315), ((3, 1, 3), 120), ((1, 3, -3), 180)):
                lamp = bpy.data.lights.new("Studio light", "AREA")
                owned.append(lamp)
                light = place(lamp.name, lamp)
                light.location = center + rotation @ (Vector(offset).normalized() * radius * 3)
                light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()
                lamp.energy = intensity * radius ** 2
                lamp.shape = "DISK"
                lamp.size = radius * 1.5
            scene.world = bpy.data.worlds.new("Preview studio")
            owned.append(scene.world)
            scene.world.color = (0.09,) * 3
            scene.render.engine = "BLENDER_EEVEE"
            scene.eevee.taa_render_samples = 16
            scene.view_settings.view_transform = "Standard"
            scene.view_settings.exposure = -0.75
            scene.render.resolution_x = scene.render.resolution_y = 640
            scene.render.resolution_percentage = 100
            scene.render.filepath = os.path.join(folder, "preview.png")
            if bpy.ops.render.render(scene=scene.name, write_still=True) != {"FINISHED"}:
                raise RuntimeError("Blender cancelled the preview render.")
            image = bpy.data.images.load(scene.render.filepath, check_existing=False)
            owned.append(image)
            image.pack()
            image.name = "Deadlock Shader Preview"
            owned.remove(image)
            return image, warnings
    finally:
        bpy.data.batch_remove(owned)
