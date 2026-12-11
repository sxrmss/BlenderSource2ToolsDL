"""Blender objects -> scene.Scene (Source space) for the DMX writer.

The skeleton is the armature's rest pose read through the bone frames (:mod:`rig`), so it is the exact Source
bind pose.  Meshes are triangulated; per-corner normals and UVs are kept; weights come from vertex groups that
name a bone of the armature (max 4 per vertex by default, normalised).
"""
from __future__ import annotations

import bpy
from mathutils import Matrix

from ..core import scene as S
from . import convert, groups, importer, rig


class ExportError(RuntimeError):
    pass


def collect_skeleton(arm_obj, world=False):
    """(scene.Skeleton, [Blender bone names aligned with the bones]).  ``world``: include the armature object's
    transform (scale-free frames, so a x0.01 rig from another app lands at its real size)."""
    skel = S.Skeleton()
    obj_m = arm_obj.matrix_world if world else Matrix.Identity(4)
    bones = rig.parent_first(list(arm_obj.data.bones))
    index, frames, names, used = {}, {}, [], set()
    for b in bones:
        f = convert.no_scale(obj_m @ rig.frame_of(b))
        frames[b.name] = f
        par = b.parent.name if b.parent is not None else None
        local = frames[par].inverted() @ f if par else f
        pos, rot = convert.matrix_to_source(local)
        nm = rig.s2_name(b)
        base, k = nm, 1
        while nm in used:
            k += 1
            nm = "%s_%d" % (base, k)
        used.add(nm)
        index[b.name] = len(skel.bones)
        skel.bones.append(S.Bone(name=nm, parent=index[par] if par else -1, position=pos, rotation=rot))
        names.append(b.name)
    return skel, names


def material_info(mat):
    if mat is None:
        return "default", ""
    return mat.get(importer.MAT_NAME) or mat.name, mat.get(importer.MAT_PATH) or ""


def export_mesh(obj, scene, bone_index, arm_obj, opts, warnings):
    me = obj.data
    if opts.get("world") or arm_obj is None:
        to_space = obj.matrix_world
    else:
        to_space = arm_obj.matrix_world.inverted() @ obj.matrix_world
    rot = to_space.to_3x3().inverted().transposed()
    positions = [convert.pos_to_source(to_space @ v.co) for v in me.vertices]
    me.calc_loop_triangles()
    cn = me.corner_normals
    uv_layers = list(me.uv_layers)
    active = me.uv_layers.active
    if active is not None:
        uv_layers.sort(key=lambda layer: layer.name != active.name)
    mat_idx = []
    for slot in obj.material_slots:
        name, path = material_info(slot.material)
        mat_idx.append(scene.material_index(name, path))
    default_mat = None
    faces, f_mats, normals, uvs = [], [], [], []
    extra = [[] for _ in uv_layers[1:]]
    for tri in me.loop_triangles:
        faces.append(tuple(tri.vertices))
        mi = tri.material_index
        if 0 <= mi < len(mat_idx):
            f_mats.append(mat_idx[mi])
        else:
            if default_mat is None:
                default_mat = scene.material_index("default")
            f_mats.append(default_mat)
        for li in tri.loops:
            n = (rot @ cn[li].vector).normalized()
            normals.append(convert.dir_to_source(n))
            if uv_layers:
                uv = uv_layers[0].data[li].uv
                uvs.append((uv[0], uv[1]))
            for k, layer in enumerate(uv_layers[1:]):
                uv = layer.data[li].uv
                extra[k].append((uv[0], uv[1]))
    mesh = S.Mesh(name=obj.get(importer.MESH_PROP) or obj.name, positions=positions, faces=faces,
                  face_materials=f_mats, normals=normals, uvs=uvs)
    for layer, lst in zip(uv_layers[1:], extra):
        mesh.extra_uvs[layer.name] = lst
    for g in obj.vertex_groups:
        if g.name.startswith("cloth_") and g.name not in bone_index:
            mesh.vertex_floats[g.name] = [next((x.weight for x in v.groups if x.group == g.index), 0.0)
                                          for v in me.vertices]
    if bone_index:
        cols = {g.index: bone_index.get(g.name) for g in obj.vertex_groups}
        max_inf = int(opts.get("max_influences", 4))
        min_w = float(opts.get("min_weight", 1e-4))
        weights, pruned, empty = [], 0, 0
        for v in me.vertices:
            vw = [(cols[g.group], g.weight) for g in v.groups
                  if g.weight > min_w and cols.get(g.group) is not None]
            if len(vw) > max_inf:
                vw.sort(key=lambda t: -t[1])
                vw = vw[:max_inf]
                pruned += 1
            tot = sum(w for _b, w in vw)
            if tot <= 0.0:
                vw = [(0, 1.0)]
                empty += 1
            else:
                vw = [(b, w / tot) for b, w in vw]
            weights.append(vw)
        mesh.weights = weights
        if pruned:
            warnings.append("%s: %d vertices had more than %d influences (pruned)" % (mesh.name, pruned, max_inf))
        if empty:
            warnings.append("%s: %d vertices have no weights, bound to bone 0" % (mesh.name, empty))
    return mesh


def export_scene(meshes, armature=None, options=None):
    """scene.Scene from mesh objects (and the armature deforming them).  ``scene.warnings`` lists problems.

    Options: ``world`` (export in world space instead of armature space), ``max_influences`` (4),
    ``min_weight`` (1e-4)."""
    opts = dict(options or {})
    meshes = [m for m in meshes if m.type == "MESH"]
    if not meshes:
        raise ExportError("Nothing to export: no meshes.")
    arm = armature
    if arm is None:
        arms = {groups.mesh_armature(m) for m in meshes} - {None}
        if len(arms) > 1:
            raise ExportError("The meshes are bound to different armatures: %s" % ", ".join(a.name for a in arms))
        arm = arms.pop() if arms else None
    scene = S.Scene()
    warnings = []
    bone_index = {}
    if arm is not None:
        scene.skeleton, names = collect_skeleton(arm, world=bool(opts.get("world")))
        bone_index = {n: i for i, n in enumerate(names)}
    for m in meshes:
        scene.meshes.append(export_mesh(m, scene, bone_index, arm, opts, warnings))
    scene.warnings = warnings
    return scene
