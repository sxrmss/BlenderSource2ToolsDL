"""Skinning utilities on vertex groups: bone maps, prune / normalize, transfer, retarget by bone map, weight tools.

Weights live in vertex groups named after the bones of the armature that deforms the mesh (its Armature
modifier).  "Deform groups" are the groups naming a bone of that armature (every group when the mesh has no
armature); other groups (masks ...) are never touched.  All functions work in background mode (no operators,
except the optional native automatic weights in :func:`auto_weights`).
"""
from __future__ import annotations

import json
import os

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import groups, importer, rig
from ..core.bonemap_guess import mmd_deform_source

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core", "data", "bonemaps")
__all__ = ["list_bone_maps", "load_bone_map", "save_bone_map", "hierarchy", "read_weights", "write_weights",
           "go_to_bind_pose", "is_at_rest", "prune_and_normalize", "prune_small_weights", "transfer_weights_closest",
           "resolve_joint_map", "compute_retargeted_weights", "retarget_weights_by_bone_map",
           "apply_vertex_weights", "auto_weights", "bind_to_skeleton", "mirror_weights", "mirror_name",
           "selected_vertices", "smooth_weights", "copy_vertex_weights", "paste_vertex_weights", "hammer_weights",
           "select_influenced", "lock_influence", "list_influences", "open_paint_weights", "deform_group_names"]


# --------------------------------------------------------------------------- bone map presets
def list_bone_maps():
    """Names (file stems) of the JSON presets in core/data/bonemaps/."""
    if not os.path.isdir(DATA_DIR):
        return []
    return sorted(os.path.splitext(f)[0] for f in os.listdir(DATA_DIR) if f.lower().endswith(".json"))


def load_bone_map(name_or_path="valvebiped_to_deadlock"):
    """{source bone name: hero bone name} from a preset name or a json path."""
    p = name_or_path
    if not os.path.isfile(p):
        p = os.path.join(DATA_DIR, name_or_path + ("" if name_or_path.endswith(".json") else ".json"))
    with open(p, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return dict(data.get("map", data))


def save_bone_map(path, bone_map, name=""):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"name": name, "map": bone_map}, fh, indent=1)


def as_bone_map(bone_map):
    """A dict from a preset name / json path / dict / None (None = no map)."""
    if bone_map is None:
        return {}
    if isinstance(bone_map, str):
        return load_bone_map(bone_map)
    return dict(bone_map)


# --------------------------------------------------------------------------- helpers
def hierarchy(arm_obj):
    """Bone names of ``arm_obj``, parents first (the exporter's order)."""
    return [b.name for b in rig.parent_first(list(arm_obj.data.bones))]


def _keys(name, s2=None):
    out = []
    for n in (s2, name):
        if n:
            for k in (n.lower(), n.lower().replace(".", "_")):
                if k not in out:
                    out.append(k)
    return out


def bone_index(arm_obj):
    """{lower-case key: Blender bone name} by s2_name and Blender name (``.`` and ``_`` interchangeable)."""
    idx = {}
    for b in arm_obj.data.bones:
        for k in _keys(b.name, rig.s2_name(b)):
            idx.setdefault(k, b.name)
    return idx


def _prune_vertex(items, max_inf, min_w):
    items = [(k, w) for k, w in items if w > min_w]
    if len(items) > max_inf:
        items.sort(key=lambda t: -t[1])
        items = items[:max_inf]
    tot = sum(w for _, w in items)
    if tot <= 0:
        return []
    return [(k, w / tot) for k, w in items]


def _mesh_space(obj):
    """Matrix from the mesh's local space to the space weights are reasoned in (its armature's space)."""
    arm = groups.mesh_armature(obj)
    if arm is None:
        return obj.matrix_world.copy()
    return arm.matrix_world.inverted() @ obj.matrix_world


def deform_group_names(obj):
    """Names of the vertex groups that are skin weights (they name a bone of the mesh's armature)."""
    arm = groups.mesh_armature(obj)
    if arm is None:
        return [g.name for g in obj.vertex_groups]
    bones = arm.data.bones
    return [g.name for g in obj.vertex_groups if g.name in bones]


def read_weights(obj, deform_only=True):
    """Per vertex ``{group name: weight}`` (weights > 0; deform groups only unless ``deform_only=False``)."""
    names = {g.index: g.name for g in obj.vertex_groups}
    keep = set(deform_group_names(obj)) if deform_only else set(names.values())
    out = []
    for v in obj.data.vertices:
        d = {}
        for g in v.groups:
            n = names.get(g.group)
            if n in keep and g.weight > 0.0:
                d[n] = g.weight
        out.append(d)
    return out


def write_weights(obj, per_vertex, vertex_ids=None, managed=None):
    """Write ``per_vertex`` (``{name: w}`` dicts or ``[(name, w)]`` lists) to ``obj``.  Only the ``managed`` groups
    (default: the deform groups) of the given vertices are replaced; other groups are kept.  Missing groups are
    created.  ``vertex_ids``: the vertices ``per_vertex`` is aligned with (default all)."""
    if obj.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    managed = set(deform_group_names(obj) if managed is None else managed)
    for vw in per_vertex:
        for g in (vw.keys() if isinstance(vw, dict) else (k for k, _w in vw)):
            managed.add(g)
            if g not in obj.vertex_groups:
                obj.vertex_groups.new(name=g)
    index = {g.name: g.index for g in obj.vertex_groups}
    managed_idx = {index[g] for g in managed if g in index}
    ids = range(len(obj.data.vertices)) if vertex_ids is None else vertex_ids
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    dl = bm.verts.layers.deform.verify()
    bm.verts.ensure_lookup_table()
    for vid, vw in zip(ids, per_vertex):
        d = bm.verts[vid][dl]
        keep = [(k, w) for k, w in d.items() if k not in managed_idx]
        d.clear()
        for k, w in keep:
            d[k] = w
        for g, w in (vw.items() if isinstance(vw, dict) else vw):
            if w > 0.0:
                d[index[g]] = w
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def go_to_bind_pose(arm_obj):
    """Back to the rest pose (every pose bone's transform cleared).  Returns the armature."""
    for pb in arm_obj.pose.bones:
        pb.matrix_basis.identity()
    bpy.context.view_layer.update()
    return arm_obj


def is_at_rest(arm_obj, tol=1e-5):
    for pb in arm_obj.pose.bones:
        m = pb.matrix_basis
        for r in range(4):
            for c in range(4):
                if abs(m[r][c] - (1.0 if r == c else 0.0)) > tol:
                    return False
    return True


# --------------------------------------------------------------------------- prune / bind
def prune_and_normalize(obj, max_inf=4, min_weight=0.001):
    """Keep the ``max_inf`` largest weights per vertex (> ``min_weight``) and normalize.  Vertices that would lose
    every weight keep their strongest one.  Returns dict(vertices, changed)."""
    cur = read_weights(obj)
    out, changed = [], 0
    for d in cur:
        items = list(d.items())
        pr = _prune_vertex(items, max_inf, min_weight)
        if not pr and items:
            pr = [(max(items, key=lambda t: t[1])[0], 1.0)]
        if len(pr) != len(items) or abs(sum(w for _, w in items) - 1.0) > 1e-4:
            changed += 1
        out.append(pr)
    write_weights(obj, out)
    return {"vertices": len(cur), "changed": changed}


def prune_small_weights(obj, threshold=0.02, max_influences=4):
    """Remove weights below ``threshold`` and keep at most ``max_influences`` per vertex (normalized)."""
    return prune_and_normalize(obj, max_influences, threshold)


def apply_vertex_weights(obj, per_vertex, arm_obj, max_influences=4):
    """Replace every vertex group of ``obj`` with ``per_vertex`` [[(bone, w)]] (pruned) and bind it to ``arm_obj``."""
    pv = []
    for vw in per_vertex:
        items = list(vw.items()) if isinstance(vw, dict) else list(vw)
        pr = _prune_vertex(items, max_influences, 0.0)
        pv.append(pr)
    importer.set_weights(obj, pv)
    importer.bind(obj, arm_obj)
    return obj


def _closest_bone_weights(obj, arm_obj, bones):
    """Each vertex 100% on the bone whose segment (head -> tail) is closest (Maya's closest-distance bind)."""
    to_arm = arm_obj.matrix_world.inverted() @ obj.matrix_world
    segs = [(b.name, b.head_local.copy(), b.tail_local.copy()) for b in arm_obj.data.bones if b.name in bones]
    out = []
    for v in obj.data.vertices:
        p = to_arm @ v.co
        best, bd = None, None
        for n, h, t in segs:
            d = t - h
            k = 0.0 if d.length_squared < 1e-12 else max(0.0, min(1.0, (p - h).dot(d) / d.length_squared))
            dist = (h + d * k - p).length
            if bd is None or dist < bd:
                best, bd = n, dist
        out.append([(best, 1.0)] if best else [])
    return out


def auto_weights(obj, arm_obj, bones=None, max_influences=4):
    """Blender's automatic weights (bone heat) from ``bones`` (default: the deform bones) onto ``obj``, then
    pruned to ``max_influences``.  Vertices bone heat leaves empty get the closest bone.  Returns ``obj``."""
    vl = bpy.context.view_layer
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    saved = {b.name: b.use_deform for b in arm_obj.data.bones}
    use = set(bones) if bones is not None else {n for n, d in saved.items() if d}
    for b in arm_obj.data.bones:
        b.use_deform = b.name in use
    for md in [m for m in obj.modifiers if m.type == "ARMATURE"]:
        obj.modifiers.remove(md)
    obj.vertex_groups.clear()
    prev_sel = [o for o in vl.objects if o.select_get()]
    prev_active = vl.objects.active
    hidden = [o for o in (obj, arm_obj) if o.hide_get()]
    for o in hidden:
        o.hide_set(False)
    ok = True
    try:
        for o in prev_sel:
            o.select_set(False)
        obj.select_set(True)
        arm_obj.select_set(True)
        vl.objects.active = arm_obj
        with bpy.context.temp_override(active_object=arm_obj, object=arm_obj, selected_objects=[obj, arm_obj],
                                       selected_editable_objects=[obj, arm_obj]):
            bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except RuntimeError as e:
        print("[Source2] automatic weights failed (%s): closest bone instead" % e)
        ok = False
    finally:
        for b in arm_obj.data.bones:
            b.use_deform = saved.get(b.name, True)
        obj.select_set(False)
        arm_obj.select_set(False)
        for o in prev_sel:
            if o.name in vl.objects:
                o.select_set(True)
        for o in hidden:
            o.hide_set(True)
        if prev_active is not None and prev_active.name in vl.objects:
            vl.objects.active = prev_active
    cur = read_weights(obj, deform_only=False) if ok else [{} for _ in obj.data.vertices]
    if any(not d for d in cur):
        near = _closest_bone_weights(obj, arm_obj, use)
        cur = [d if d else dict(n) for d, n in zip(cur, near)]
    used = sorted({g for d in cur for g in d})
    for g in [g for g in obj.vertex_groups if g.name not in used]:
        obj.vertex_groups.remove(g)
    apply_vertex_weights(obj, cur, arm_obj, max_influences)
    return obj


def bind_to_skeleton(obj, arm_obj, max_influences=4):
    """Bind ``obj`` to every bone of ``arm_obj`` with automatic weights."""
    return auto_weights(obj, arm_obj, [b.name for b in arm_obj.data.bones], max_influences)


# --------------------------------------------------------------------------- transfer
def _surface_weights(donor, donor_weights, points_world, max_influences=4, donor_points=None):
    """Per point: the donor's weights at the closest surface point (inverse square distance blend of that face's
    vertices).  ``donor_points``: donor vertex positions in world space (default: its rest shape)."""
    if donor_points is None:
        mw = donor.matrix_world
        donor_points = [mw @ v.co for v in donor.data.vertices]
    polys = [tuple(p.vertices) for p in donor.data.polygons]
    tree = BVHTree.FromPolygons(donor_points, polys)
    out = []
    for p in points_world:
        hit = tree.find_nearest(p)
        if hit[0] is None:
            out.append([])
            continue
        cp, _n, face, _d = hit
        vids = polys[face]
        inv = [1.0 / (max((donor_points[v] - cp).length, 1e-6) ** 2) for v in vids]
        tot = sum(inv)
        acc = {}
        for v, wv in zip(vids, inv):
            for g, x in donor_weights[v].items():
                acc[g] = acc.get(g, 0.0) + x * wv / tot
        pr = _prune_vertex(list(acc.items()), max_influences, 1e-3)
        if not pr and acc:
            pr = [(max(acc.items(), key=lambda t: t[1])[0], 1.0)]
        out.append(pr)
    return out


def transfer_weights_closest(src_obj, dst_obj, max_influences=4):
    """Give ``dst_obj`` the weights of the closest point on ``src_obj``'s surface (world space) and bind it to
    ``src_obj``'s armature.  Returns ``dst_obj``."""
    arm = groups.mesh_armature(src_obj)
    if arm is None:
        raise ValueError("%s is not skinned" % src_obj.name)
    pts = [dst_obj.matrix_world @ v.co for v in dst_obj.data.vertices]
    pv = _surface_weights(src_obj, read_weights(src_obj), pts, max_influences)
    return apply_vertex_weights(dst_obj, pv, arm, max_influences)


# --------------------------------------------------------------------------- retarget
def resolve_joint_map(src_names, bone_map, dst_arm, src_arm=None):
    """Map every source bone / group name to a bone of ``dst_arm``.

    Mapped names use ``bone_map`` (s2_name / Blender name, case-insensitive, ``.`` == ``_``); unmapped ones fall
    back to their nearest mapped ancestor in ``src_arm``, then to the destination root.
    Returns ({src name: dst bone name}, [src names that fell back]).
    """
    dst_idx = bone_index(dst_arm)
    lowmap = {}
    for k, v in (bone_map or {}).items():
        if v:
            for key in _keys(k):
                lowmap.setdefault(key, v)
    order = hierarchy(dst_arm)
    dst_root = order[0] if order else None
    src_bones = src_arm.data.bones if src_arm is not None else {}

    def direct(n):
        b = src_bones.get(n) if src_arm is not None else None
        for key in _keys(n, rig.s2_name(b) if b is not None else None):
            tgt = lowmap.get(key)
            if tgt:
                for tk in _keys(tgt):
                    if tk in dst_idx:
                        return dst_idx[tk]
        return None

    memo, fallbacks = {}, []

    def resolve(n):
        if n in memo:
            return memo[n]
        d = direct(n)
        if d is None:
            canonical = mmd_deform_source(n)
            if canonical != n:
                d = direct(canonical)
        if d is None:
            fallbacks.append(n)
            b = src_bones.get(n) if src_arm is not None else None
            d = resolve(b.parent.name) if b is not None and b.parent is not None else dst_root
        memo[n] = d
        return d

    return {n: resolve(n) for n in src_names}, fallbacks


def compute_retargeted_weights(obj, bone_map, dst_arm, max_influences=4, min_weight=1e-4):
    """Per vertex weights of ``obj`` summed into the mapped bones of ``dst_arm``.
    Returns (per_vertex [[(dst bone, w)]], joint map, fallbacks)."""
    cur = read_weights(obj)
    names = sorted({g for d in cur for g in d})
    jmap, fallbacks = resolve_joint_map(names, as_bone_map(bone_map), dst_arm, groups.mesh_armature(obj))
    per_vertex = []
    for d in cur:
        acc = {}
        for g, x in d.items():
            t = jmap[g]
            acc[t] = acc.get(t, 0.0) + x
        pr = _prune_vertex(list(acc.items()), max_influences, min_weight)
        if not pr and acc:
            pr = [(max(acc.items(), key=lambda t: t[1])[0], 1.0)]
        per_vertex.append(pr)
    return per_vertex, jmap, fallbacks


def _bake_current_shape(obj):
    """When the mesh's armature is posed, make the deformed shape the mesh's shape (vertex count permitting)."""
    arm = groups.mesh_armature(obj)
    if arm is None or is_at_rest(arm):
        return False
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        if len(me.vertices) != len(obj.data.vertices):
            return False
        co = [0.0] * (3 * len(me.vertices))
        me.vertices.foreach_get("co", co)
    finally:
        ev.to_mesh_clear()
    obj.data.vertices.foreach_set("co", co)
    obj.data.update()
    print("[Source2] %s: the armature was not at rest; kept the deformed shape" % obj.name)
    return True


def retarget_weights_by_bone_map(obj, bone_map, dst_arm, max_influences=4):
    """THE key tool: rebind ``obj`` (skinned to its own skeleton) to ``dst_arm`` keeping the artist's weights.
    Source weights are summed into the mapped destination bones; unmapped bones fall back to their nearest mapped
    ancestor.  A posed source keeps its current (deformed) shape.  Returns dict(joint_map, fallbacks, influences)."""
    per_vertex, jmap, fallbacks = compute_retargeted_weights(obj, bone_map, dst_arm, max_influences)
    _bake_current_shape(obj)
    apply_vertex_weights(obj, per_vertex, dst_arm, max_influences)
    used = sorted({j for pv in per_vertex for j, _ in pv})
    return {"joint_map": jmap, "fallbacks": fallbacks, "influences": used}


# --------------------------------------------------------------------------- weight tools
def mirror_name(name):
    """``arm_L`` <-> ``arm_R`` (exactly one ``L`` / ``R`` token between ``_`` or ``.``), else None."""
    for sep in ("_", "."):
        toks = name.split(sep)
        hit = [i for i, t in enumerate(toks) if t in ("L", "R")]
        if len(hit) == 1:
            toks[hit[0]] = "R" if toks[hit[0]] == "L" else "L"
            return sep.join(toks)
    return None


def mirror_weights(obj, direction="L->R", tol=1e-4):
    """Mirror weights across the X=0 plane of the armature (Blender: the hero's left is +X).  ``"L->R"`` copies the
    left side onto the right side.  Each target vertex takes the weights of the source-side vertex nearest to its
    mirror image, with ``_L`` / ``_R`` bone names swapped.  Returns the number of vertices written."""
    left_to_right = direction.upper().startswith("L")
    sign = 1.0 if left_to_right else -1.0
    m = _mesh_space(obj)
    pts = [m @ v.co for v in obj.data.vertices]
    src = [i for i, p in enumerate(pts) if p.x * sign >= -tol]
    dst = [i for i, p in enumerate(pts) if p.x * sign < -tol]
    if not src or not dst:
        return 0
    kd = KDTree(len(src))
    for i in src:
        kd.insert(pts[i], i)
    kd.balance()
    cur = read_weights(obj)
    arm = groups.mesh_armature(obj)
    bones = arm.data.bones if arm is not None else None
    out = []
    for i in dst:
        p = pts[i]
        _co, j, _d = kd.find(Vector((-p.x, p.y, p.z)))
        d = {}
        for g, w in cur[j].items():
            mg = mirror_name(g)
            if mg is None or (bones is not None and mg not in bones):
                mg = g
            d[mg] = d.get(mg, 0.0) + w
        out.append(d)
    write_weights(obj, out, dst)
    return len(dst)


def selected_vertices(obj=None):
    """(mesh object, [vertex ids]) of the selected vertices (default: the active object)."""
    obj = obj or bpy.context.view_layer.objects.active
    if obj is None or obj.type != "MESH":
        raise ValueError("Select vertices on a mesh first.")
    if obj.mode == "EDIT":
        obj.update_from_editmode()
    ids = [v.index for v in obj.data.vertices if v.select]
    if not ids:
        raise ValueError("Select vertices (or faces/edges) first.")
    return obj, ids


def _neighbours(obj, ids=None):
    nb = {}
    for e in obj.data.edges:
        a, b = e.vertices
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    return nb if ids is None else {v: nb.get(v, []) for v in ids}


def smooth_weights(obj=None, vertex_ids=None, iterations=1, strength=0.5, max_influences=4):
    """Blend each vertex's weights with the average of its neighbours (``strength`` 0..1).  Returns #vertices."""
    if vertex_ids is None:
        obj, vertex_ids = selected_vertices(obj)
    cur = read_weights(obj)
    nbr = _neighbours(obj, vertex_ids)
    for _ in range(max(1, int(iterations))):
        nxt = list(cur)
        for v in vertex_ids:
            nb = nbr[v]
            if not nb:
                continue
            keys = set(cur[v])
            for u in nb:
                keys.update(cur[u])
            nxt[v] = {k: cur[v].get(k, 0.0) * (1.0 - strength) +
                      sum(cur[u].get(k, 0.0) for u in nb) / len(nb) * strength for k in keys}
        cur = nxt
    write_weights(obj, [_prune_vertex(list(cur[v].items()), max_influences, 1e-4) for v in vertex_ids], vertex_ids)
    return len(vertex_ids)


def delete_bone_faces(meshes, arm_obj, bones, with_children=True):
    """Delete the faces whose every vertex is skinned mostly to one of ``bones`` (a hand hidden in a sleeve, a
    head under a helmet...).  ``with_children``: the hero bones below them count too (never added physics
    bones: a cuff hanging from the hand stays).  Returns the number of faces."""
    names = set(bones)
    if with_children:
        for n in list(names):
            b = arm_obj.data.bones.get(n)
            if b is not None:
                names.update(c.name for c in b.children_recursive if not c.get("s2_extra"))
    removed = 0
    for m in meshes:
        gi = {g.index: g.name for g in m.vertex_groups}
        own = set()
        for v in m.data.vertices:
            best = max(v.groups, key=lambda g: g.weight, default=None)
            if best is not None and gi.get(best.group) in names:
                own.add(v.index)
        if not own:
            continue
        bm = bmesh.new()
        bm.from_mesh(m.data)
        faces = [f for f in bm.faces if all(v.index in own for v in f.verts)]
        removed += len(faces)
        bmesh.ops.delete(bm, geom=faces, context="FACES")
        bm.to_mesh(m.data)
        bm.free()
        m.data.update()
    return removed


_CLIPBOARD = {}


def copy_vertex_weights(obj=None, vertex_ids=None):
    """Remember the AVERAGE weights of the selected vertices ({group name: weight}, normalized)."""
    if vertex_ids is None:
        obj, vertex_ids = selected_vertices(obj)
    cur = read_weights(obj)
    acc = {}
    for v in vertex_ids:
        for g, x in cur[v].items():
            acc[g] = acc.get(g, 0.0) + x
    tot = sum(acc.values())
    _CLIPBOARD.clear()
    if tot > 0:
        _CLIPBOARD.update({g: w / tot for g, w in acc.items()})
    return dict(_CLIPBOARD)


def paste_vertex_weights(obj=None, vertex_ids=None, max_influences=4):
    """Assign the copied weights to the selected vertices.  Returns #vertices."""
    if not _CLIPBOARD:
        raise ValueError("Nothing copied: select vertices and use Copy first.")
    if vertex_ids is None:
        obj, vertex_ids = selected_vertices(obj)
    pr = _prune_vertex(list(_CLIPBOARD.items()), max_influences, 1e-4)
    write_weights(obj, [pr] * len(vertex_ids), vertex_ids)
    return len(vertex_ids)


def hammer_weights(obj=None, vertex_ids=None, max_influences=4):
    """Weight hammer: each vertex takes the average weights of its unselected neighbours (all neighbours when
    every neighbour is selected), fixing spikes.  Returns #vertices changed."""
    if vertex_ids is None:
        obj, vertex_ids = selected_vertices(obj)
    cur = read_weights(obj)
    sel = set(vertex_ids)
    nbr = _neighbours(obj, vertex_ids)
    ids, out = [], []
    for v in vertex_ids:
        nb = [u for u in nbr[v] if u not in sel] or nbr[v]
        if not nb:
            continue
        acc = {}
        for u in nb:
            for g, x in cur[u].items():
                acc[g] = acc.get(g, 0.0) + x / len(nb)
        pr = _prune_vertex(list(acc.items()), max_influences, 1e-4)
        if pr:
            ids.append(v)
            out.append(pr)
    write_weights(obj, out, ids)
    return len(ids)


def select_influenced(obj, bone, threshold=0.01):
    """Select (only) the vertices of ``obj`` that ``bone`` influences by more than ``threshold``.  Returns ids."""
    g = obj.vertex_groups.get(bone)
    ids = []
    if g is not None:
        gi = g.index
        for v in obj.data.vertices:
            for e in v.groups:
                if e.group == gi and e.weight > threshold:
                    ids.append(v.index)
                    break
    if obj.mode == "EDIT":
        bpy.ops.object.mode_set(mode="OBJECT")
    s = set(ids)
    me = obj.data
    me.vertices.foreach_set("select", [v.index in s for v in me.vertices])
    me.edges.foreach_set("select", [all(i in s for i in e.vertices) for e in me.edges])
    me.polygons.foreach_set("select", [all(i in s for i in p.vertices) for p in me.polygons])
    me.update()
    return ids


def lock_influence(obj, bone, lock=True):
    """Lock / unlock a bone's vertex group on ``obj`` (locked groups keep their weight while painting others)."""
    g = obj.vertex_groups.get(bone) or obj.vertex_groups.new(name=bone)
    g.lock_weight = bool(lock)
    return bool(lock)


def list_influences(obj):
    """[(group name, locked)] of the deform groups of ``obj``."""
    names = set(deform_group_names(obj))
    return [(g.name, bool(g.lock_weight)) for g in obj.vertex_groups if g.name in names]


def open_paint_weights(obj=None):
    """Make ``obj`` (default: active) the active object in Weight Paint mode.  Returns the object."""
    vl = bpy.context.view_layer
    obj = obj or vl.objects.active
    if obj is None or obj.type != "MESH":
        raise ValueError("Select a skinned mesh first.")
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    vl.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    return obj
