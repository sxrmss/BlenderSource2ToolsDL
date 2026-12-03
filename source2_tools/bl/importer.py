"""scene.Scene -> Blender objects: one armature, skinned meshes (vertex groups + Armature modifier), materials.

    res = import_scene(scene, {"name": "necro_hero", "kind": "hero", "textures": False})
    res = import_scene(more, {"merge_into": res["armature"], "collection": res["collection"]})  # same skeleton

Returns dict(collection, armature, meshes, materials, bones, seconds).  ``bones[i]`` is the Blender bone name of
``scene.skeleton.bones[i]``.  Materials keep ``s2_material_name`` / ``s2_material_path`` for the exporter.
"""
from __future__ import annotations

import os
import time

import bmesh
import bpy
from mathutils import Matrix

from . import convert, groups, rig

MAT_NAME, MAT_PATH = "s2_material_name", "s2_material_path"
MESH_PROP = "s2_mesh_name"
MAX_NAME = 63
HERO_COLOR_LAYER = "Source2 Vertex Color"


def short(name, default="node"):
    name = (name or default).strip() or default
    return name[:MAX_NAME]


# --------------------------------------------------------------------------- skeleton
def _world_frames(skeleton):
    out = []
    for b in skeleton.bones:
        local = convert.matrix_from_source(b.position, b.rotation)
        out.append(local if b.parent < 0 else out[b.parent] @ local)
    return out


def create_armature(skeleton, name, collection, merge_into=None):
    """Armature object for ``skeleton`` (or add missing bones to ``merge_into``).  Returns (object, bone names)."""
    frames = _world_frames(skeleton)
    if merge_into is not None:
        arm_obj = merge_into
        existing = {rig.s2_name(b).lower(): b.name for b in arm_obj.data.bones}
        existing.update({b.name.lower(): b.name for b in arm_obj.data.bones})
        names = [existing.get(b.name.lower()) for b in skeleton.bones]
        missing = [i for i, n in enumerate(names) if n is None]
        if missing:
            with rig.edit_mode(arm_obj) as ebs:
                for i in missing:
                    b = skeleton.bones[i]
                    eb = ebs.new(short(b.name, "bone"))
                    eb.length = rig.LEAF_LEN
                    off = rig.aim_offset(frames[i])
                    eb.matrix = rig.bone_matrix(frames[i], off)
                    eb.length = rig.LEAF_LEN
                    if b.parent >= 0 and names[b.parent]:
                        eb.parent = ebs[names[b.parent]]
                    eb[rig.PROP_NAME] = b.name
                    rig.set_offset(eb, off)
                    names[i] = eb.name
        return arm_obj, names
    arm = bpy.data.armatures.new(short(name))
    arm.display_type = "STICK"
    arm_obj = bpy.data.objects.new(short(name), arm)
    arm_obj.show_in_front = True
    collection.objects.link(arm_obj)
    specs = [(short(b.name, "bone"), b.parent, frames[i], b.name) for i, b in enumerate(skeleton.bones)]
    names = rig.build_bones(arm_obj, specs)
    return arm_obj, names


# --------------------------------------------------------------------------- materials
def _image(path, non_color=False):
    img = bpy.data.images.load(path, check_existing=True)
    if non_color:
        try:
            img.colorspace_settings.name = "Non-Color"
        except TypeError:
            pass
    return img


def create_material(mat, opts):
    """Blender material for scene.Material (Principled BSDF, colour + optional normal map)."""
    m = bpy.data.materials.new(short(mat.name, "material"))
    m[MAT_NAME] = mat.name
    m[MAT_PATH] = mat.path or mat.name
    tex = getattr(mat, "textures", None) or {}
    nt = m.node_tree
    bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if not opts.get("textures", True) or bsdf is None:
        return m
    color = tex.get("color")
    if color and os.path.isfile(color):
        try:
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = _image(color)
            node.location = (-420, 260)
            nt.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
        except Exception as e:  # noqa: BLE001
            print("[Source2] texture hookup failed for %s: %s" % (mat.name, e))
    normal = tex.get("normal")
    if opts.get("normal_maps") and normal and os.path.isfile(normal):
        try:
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = _image(normal, non_color=True)
            node.location = (-620, -200)
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.location = (-300, -200)
            nt.links.new(node.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        except Exception as e:  # noqa: BLE001
            print("[Source2] normal map hookup failed for %s: %s" % (mat.name, e))
    return m


# --------------------------------------------------------------------------- meshes
def create_mesh(mesh, collection, materials, arm_obj=None, bone_names=None):
    """Mesh object for scene.Mesh, skinned to ``arm_obj`` when it has weights (or a parent bone)."""
    pos = convert.positions_to_bl(mesh.positions)
    me = bpy.data.meshes.new(short(mesh.name, "mesh"))
    me.from_pydata(pos, [], [tuple(f) for f in mesh.faces])
    nloops = len(me.loops)
    if mesh.corner_colors and len(mesh.corner_colors) == nloops:
        attr = me.color_attributes.new(name=HERO_COLOR_LAYER, type="BYTE_COLOR", domain="CORNER")
        attr.data.foreach_set("color_srgb", [c for rgba in mesh.corner_colors for c in rgba])
    if mesh.uvs and len(mesh.uvs) == nloops:
        uvl = me.uv_layers.new(name="UVMap")
        uvl.data.foreach_set("uv", [c for uv in mesh.uvs for c in uv])
    for nm, lst in (mesh.extra_uvs or {}).items():
        if len(lst) == nloops:
            uvl = me.uv_layers.new(name=short(nm.replace("$", "_"), "uv"))
            uvl.data.foreach_set("uv", [c for uv in lst for c in uv])
    used = sorted(set(mesh.face_materials)) if mesh.face_materials else []
    slot = {mi: k for k, mi in enumerate(used)}
    for mi in used:
        me.materials.append(materials[mi] if 0 <= mi < len(materials) else None)
    if mesh.face_materials and len(mesh.face_materials) == len(me.polygons):
        me.polygons.foreach_set("material_index", [slot[mi] for mi in mesh.face_materials])
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if mesh.normals and len(mesh.normals) == nloops:
        me.normals_split_custom_set([convert.dir_to_bl(n) for n in mesh.normals])
    me.update()
    obj = bpy.data.objects.new(short(mesh.name, "mesh"), me)
    obj[MESH_PROP] = mesh.name
    collection.objects.link(obj)
    if arm_obj is not None and bone_names:
        weights = mesh.weights
        if not weights and 0 <= mesh.parent_bone < len(bone_names):
            weights = [[(mesh.parent_bone, 1.0)]] * len(mesh.positions)
        if weights:
            set_weights(obj, [[(bone_names[b], w) for b, w in vw if 0 <= b < len(bone_names) and bone_names[b]]
                              for vw in weights])
            bind(obj, arm_obj)
    return obj


def set_weights(obj, per_vertex):
    """Replace all vertex groups of ``obj`` with ``per_vertex`` = [[(group name, weight)]] (one list per vertex)."""
    obj.vertex_groups.clear()
    index = {}
    for vw in per_vertex:
        for g, _w in vw:
            if g not in index:
                index[g] = obj.vertex_groups.new(name=g).index
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    dl = bm.verts.layers.deform.verify()
    bm.verts.ensure_lookup_table()
    for v, vw in zip(bm.verts, per_vertex):
        d = v[dl]
        for g, w in vw:
            if w > 0.0:
                d[index[g]] = w
    bm.to_mesh(obj.data)
    bm.free()


def bind(obj, arm_obj):
    """Parent ``obj`` to ``arm_obj`` (keeping its world position) with one Armature modifier."""
    for md in [m for m in obj.modifiers if m.type == "ARMATURE"]:
        obj.modifiers.remove(md)
    mw = obj.matrix_world.copy()
    obj.parent = arm_obj
    obj.parent_type = "OBJECT"
    obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()
    obj.matrix_world = mw
    md = obj.modifiers.new("Armature", "ARMATURE")
    md.object = arm_obj
    md.use_vertex_groups = True
    md.use_bone_envelopes = False
    return md


# --------------------------------------------------------------------------- whole scene
def import_scene(scene, options=None):
    t0 = time.time()
    opts = dict(options or {})
    name = opts.get("name") or os.path.splitext(os.path.basename(scene.source_path or ""))[0] or "source2_model"
    merge_into = opts.get("merge_into")
    col = opts.get("collection")
    if col is None:
        col = groups.new_group(short(name), opts.get("kind", "model"), replace=bool(opts.get("replace")))
    arm_obj, bone_names = None, []
    if scene.skeleton.bones:
        arm_obj, bone_names = create_armature(scene.skeleton, name, col, merge_into=merge_into)
    elif merge_into is not None:
        arm_obj = merge_into
    mats = []
    cache = opts.get("material_cache")
    for m in scene.materials:
        if cache is not None and m.name in cache:
            mats.append(cache[m.name])
            continue
        bm = create_material(m, opts)
        if cache is not None:
            cache[m.name] = bm
        mats.append(bm)
    meshes = []
    for mesh in scene.meshes:
        meshes.append(create_mesh(mesh, col, mats, arm_obj, bone_names))
    return {"collection": col, "armature": arm_obj, "meshes": meshes, "materials": mats, "bones": bone_names,
            "seconds": time.time() - t0}


def identity(obj):
    obj.matrix_world = Matrix.Identity(4)
