"""Pre-export validation.  Every check returns/extends a list of ``(severity, message, components)``.

Components are tuples ``(object name, domain, index)`` with domain ``"VERT"``, ``"EDGE"``, ``"FACE"``,
``"OBJECT"`` (index None) or ``"BONE"`` (object = armature, index = bone name); :func:`select_components`
selects them.
"""
from __future__ import annotations

import json
import re

import bmesh
import bpy
from mathutils import Matrix

from . import groups, importer, rig

ERROR, WARNING, INFO = "error", "warning", "info"
_LIMIT = 5000
_DEFAULT_MAT = re.compile(r"^Material(\.\d{3})?$")


def load_hero_bone_names(hero_skeleton):
    """Accept None, a list/set of names, a dict {"bones": [...]} / {name: ...}, a scene.Skeleton, an armature
    object, or a json path.  Returns a set of lower-case Source bone names (or None)."""
    if hero_skeleton is None:
        return None
    if isinstance(hero_skeleton, str):
        with open(hero_skeleton, "r") as fh:
            hero_skeleton = json.load(fh)
    if isinstance(hero_skeleton, bpy.types.Object) and hero_skeleton.type == "ARMATURE":
        return set(rig.s2_name(b).lower() for b in hero_skeleton.data.bones)
    if hasattr(hero_skeleton, "bones") and not isinstance(hero_skeleton, dict):
        return set(b.name.lower() for b in hero_skeleton.bones)
    if isinstance(hero_skeleton, dict):
        hero_skeleton = hero_skeleton["bones"] if "bones" in hero_skeleton else list(hero_skeleton.keys())
    return set((b["name"] if isinstance(b, dict) else b).lower() for b in hero_skeleton)


def _gather(meshes, selection):
    if meshes:
        return [m for m in meshes if m is not None and m.type == "MESH"]
    if selection:
        try:
            sel = list(bpy.context.selected_objects)
        except AttributeError:
            sel = [o for o in bpy.data.objects if o.select_get()]
        return [o for o in sel if o.type == "MESH"]
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def _comps(obj, domain, ids):
    return [(obj.name, domain, i) for i in list(ids)[:_LIMIT]]


def _at_rest(arm_obj, tol=1e-4):
    if arm_obj.data.pose_position == "REST":
        return True
    ident = Matrix.Identity(4)
    for pb in arm_obj.pose.bones:
        m = pb.matrix_basis
        if any(abs(m[r][c] - ident[r][c]) > tol for r in range(4) for c in range(4)):
            return False
    return True


def _topology(obj, label, issues):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    try:
        nm_edges = [e.index for e in bm.edges if len(e.link_faces) > 2]
        # like Maya: open borders are fine; a vertex is a problem when its faces don't form one fan (bowtie),
        # i.e. an inner vertex Blender calls non-manifold, or a border vertex where more than 2 border edges meet
        nm_verts = [v.index for v in bm.verts if v.link_faces and not v.is_manifold and
                    (not v.is_boundary or sum(1 for e in v.link_edges if e.is_boundary) > 2)]
        seen, lamina = {}, []
        for f in bm.faces:
            key = frozenset(v.index for v in f.verts)
            if key in seen:
                lamina.append(f.index)
                lamina.append(seen[key])
            else:
                seen[key] = f.index
    finally:
        bm.free()
    # warnings, not errors: Deadlock's own hero meshes have them (double-sided cards), the compiler is fine
    if nm_verts:
        issues.append((WARNING, "%s: %d non-manifold vertices" % (label, len(nm_verts)), _comps(obj, "VERT", nm_verts)))
    if nm_edges:
        issues.append((WARNING, "%s: %d non-manifold edges" % (label, len(nm_edges)), _comps(obj, "EDGE", nm_edges)))
    if lamina:
        lamina = sorted(set(lamina))
        issues.append((WARNING, "%s: %d lamina faces" % (label, len(lamina)), _comps(obj, "FACE", lamina)))


def validate_meshes(meshes=None, hero_skeleton=None, max_influences=4, selection=True, weight_tol=1e-3):
    """Run all pre-export checks.  Returns list of (severity, message, components).

    ``meshes`` = mesh objects; when empty, ``selection=True`` uses the selected meshes and ``selection=False``
    every mesh of the scene.  ``hero_skeleton`` is anything :func:`load_hero_bone_names` accepts.
    """
    issues = []
    objs = _gather(meshes, selection)
    if not objs:
        return [(ERROR, "Nothing to validate: select a mesh.", [])]
    hero_names = load_hero_bone_names(hero_skeleton)
    for obj in objs:
        if obj.mode == "EDIT":
            obj.update_from_editmode()
        label = obj.name
        me = obj.data
        nv, nf = len(me.vertices), len(me.polygons)

        # --- UVs
        if not len(me.uv_layers):
            issues.append((ERROR, "%s: mesh has no UVs" % label, [(obj.name, "OBJECT", None)]))

        # --- topology
        _topology(obj, label, issues)

        # --- materials
        slots = obj.material_slots
        fm = [0] * nf
        if nf:
            me.polygons.foreach_get("material_index", fm)
        none_faces = [i for i, s in enumerate(fm) if not (0 <= s < len(slots)) or slots[s].material is None]
        if none_faces:
            issues.append((ERROR, "%s: %d faces have no material" % (label, len(none_faces)),
                           _comps(obj, "FACE", none_faces)))
        used = []
        for s in sorted(set(fm)):
            if 0 <= s < len(slots) and slots[s].material is not None and slots[s].material not in used:
                used.append(slots[s].material)
        for m in used:
            path = str(m.get(importer.MAT_PATH) or "")
            if not path.lower().endswith(".vmat"):
                issues.append((ERROR, "%s: material %s has no .vmat path (s2_material_path=%r); the compile "
                               "would fail. Run the swap step or Build, which assign one." % (label, m.name, path),
                               [(obj.name, "OBJECT", None)]))
        if used and not none_faces and all(_DEFAULT_MAT.match(m.name) and not m.get(importer.MAT_NAME)
                                           for m in used):
            issues.append((WARNING, "%s: only the default material is assigned" % label,
                           [(obj.name, "OBJECT", None)]))

        # --- skin
        arm = groups.mesh_armature(obj)
        has_mod = any(md.type == "ARMATURE" and md.object is not None for md in obj.modifiers)
        if arm is None or not has_mod:
            issues.append((ERROR, "%s: not bound to an armature (no Armature modifier; bind the mesh to the hero "
                                  "skeleton)" % label, [(obj.name, "OBJECT", None)]))
            continue
        bones = arm.data.bones
        group_bone = {g.index: bones.get(g.name) for g in obj.vertex_groups}
        infl = sorted({b.name for b in group_bone.values() if b is not None})
        stray = [g.name for g in obj.vertex_groups if group_bone.get(g.index) is None]

        # bone names: unknown to the hero, duplicate / renamed Source names
        if hero_names is not None:
            missing = []
            for bn in infl:
                b = bones[bn]
                nm = rig.s2_name(b)
                if b.get("s2_extra"):            # physics bone added to the hero skeleton (bl.physics)
                    continue
                if nm.lower() not in hero_names and b.name.lower() not in hero_names:
                    missing.append(nm)
            if missing:
                issues.append((ERROR, "%s: %d influences are not in the hero skeleton: %s"
                               % (label, len(missing), ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")),
                               [(arm.name, "BONE", bn) for bn in infl if rig.s2_name(bones[bn]) in missing]))
        by_s2 = {}
        for b in bones:
            by_s2.setdefault(rig.s2_name(b).lower(), []).append(b.name)
        dup = [v for v in by_s2.values() if len(v) > 1]
        if dup:
            flat = [n for v in dup for n in v]
            issues.append((ERROR, "%s: %d Source bone names are used by more than one bone of %s (%s): the copies "
                                  "export as <name>_2 and the game does not know them"
                           % (label, len(dup), arm.name, ", ".join(flat[:8])), [(arm.name, "BONE", n) for n in flat]))
        renamed = [bn for bn in infl if bones[bn].get(rig.PROP_NAME) and rig.s2_name(bones[bn]) != bn]
        if renamed:
            issues.append((INFO, "%s: %d bones were renamed in Blender; they export under their Source name (%s)"
                           % (label, len(renamed), ", ".join("%s -> %s" % (n, rig.s2_name(bones[n]))
                                                             for n in renamed[:6])),
                           [(arm.name, "BONE", n) for n in renamed]))
        if stray:
            stray_used = set()
            for v in me.vertices:
                for g in v.groups:
                    if g.weight > 1e-6 and group_bone.get(g.group) is None:
                        stray_used.add(g.group)
            names = [g.name for g in obj.vertex_groups if g.index in stray_used]
            if names:
                issues.append((WARNING, "%s: %d weighted vertex groups are not bones of %s (ignored): %s"
                               % (label, len(names), arm.name, ", ".join(names[:8]) + (" ..." if len(names) > 8 else "")),
                               [(obj.name, "OBJECT", None)]))

        # weights
        many, unnorm, zero = [], [], []
        for v in me.vertices:
            cnt, tot = 0, 0.0
            for g in v.groups:
                if g.weight > 1e-6 and group_bone.get(g.group) is not None:
                    cnt += 1
                    tot += g.weight
            if tot <= 1e-6:
                zero.append(v.index)
            else:
                if cnt > max_influences:
                    many.append(v.index)
                if abs(tot - 1.0) > weight_tol:
                    unnorm.append(v.index)
        if many:
            issues.append((ERROR, "%s: %d vertices have more than %d influences" % (label, len(many), max_influences),
                           _comps(obj, "VERT", many)))
        if unnorm:
            issues.append((WARNING, "%s: %d vertices have unnormalized weights (normalised on export)"
                           % (label, len(unnorm)), _comps(obj, "VERT", unnorm)))
        if zero:
            issues.append((ERROR, "%s: %d vertices have no weights" % (label, len(zero)), _comps(obj, "VERT", zero)))

        # --- bind pose
        if not _at_rest(arm):
            issues.append((WARNING, "%s: skeleton is not at the bind pose (the rest pose is exported; use Bind pose "
                                    "to see it)" % label, [(arm.name, "BONE", bn) for bn in infl]))
        issues.append((INFO, "%s: %d verts, %d faces, %d influences" % (label, nv, nf, len(infl)), []))
    return issues


def select_components(components):
    """Select the offending components of one issue (objects get selected, mesh elements selected on the mesh
    data / in edit mode, bones selected on the armature).  Returns the number of components selected."""
    by_obj = {}
    n = 0
    for c in components or []:
        if not isinstance(c, (tuple, list)) or len(c) != 3:
            continue
        obj = bpy.data.objects.get(c[0])
        if obj is None:
            continue
        by_obj.setdefault(obj.name, (obj, []))[1].append((c[1], c[2]))
    vl = bpy.context.view_layer
    if by_obj:
        for o in vl.objects:
            try:
                o.select_set(False)
            except RuntimeError:
                pass
    for obj, items in by_obj.values():
        try:
            obj.select_set(True)
            vl.objects.active = obj
        except RuntimeError:
            pass
        mesh_items = [(d, i) for d, i in items if d in ("VERT", "EDGE", "FACE")]
        if obj.type == "MESH" and mesh_items:
            n += _select_mesh(obj, mesh_items)
        for d, i in items:
            if d == "BONE" and obj.type == "ARMATURE":
                b = obj.pose.bones.get(i) if obj.pose is not None else None
                b = b if b is not None and hasattr(b, "select") else obj.data.bones.get(i)
                if b is not None:
                    try:
                        b.select = True
                    except AttributeError:
                        pass
                    n += 1
            elif d == "OBJECT":
                n += 1
    return n


def _select_mesh(obj, items):
    if obj.mode != "EDIT":
        me = obj.data
        sel = {"VERT": [False] * len(me.vertices), "EDGE": [False] * len(me.edges),
               "FACE": [False] * len(me.polygons)}
        n = 0
        for d, i in items:
            if isinstance(i, int) and 0 <= i < len(sel[d]):
                sel[d][i] = True
                n += 1
        for e in me.edges:
            if sel["EDGE"][e.index]:
                sel["VERT"][e.vertices[0]] = sel["VERT"][e.vertices[1]] = True
        for p in me.polygons:
            if sel["FACE"][p.index]:
                for v in p.vertices:
                    sel["VERT"][v] = True
        me.vertices.foreach_set("select", sel["VERT"])
        me.edges.foreach_set("select", sel["EDGE"])
        me.polygons.foreach_set("select", sel["FACE"])
        me.update()
        return n
    edit = True
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    for seq in (bm.verts, bm.edges, bm.faces):
        for e in seq:
            e.select_set(False)
    n = 0
    seqs = {"VERT": bm.verts, "EDGE": bm.edges, "FACE": bm.faces}
    for d, i in items:
        seq = seqs[d]
        if isinstance(i, int) and 0 <= i < len(seq):
            seq[i].select_set(True)
            n += 1
    if edit:
        bmesh.update_edit_mesh(obj.data)
    return n


def format_issues(issues):
    return "\n".join("[%s] %s" % (s.upper(), m) for s, m, _c in issues)


def has_errors(issues):
    return any(s == ERROR for s, _m, _c in issues)
