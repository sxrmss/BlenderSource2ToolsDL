"""Skeleton fitting: move the HERO skeleton into the custom model instead of re-posing the model.

    fit = create_fit_skeleton(hero_col)["armature"]          # copy of the hero armature, same bones and order
    auto_fit(fit, custom_arm, bone_map)                      # joints onto the model's anatomy
    ... manual touch-ups: snap_joint_to_selection / mirror_fit / reset_joint ...
    bind_to_fit(meshes, fit, "retarget", bone_map)           # mesh stays EXACTLY as authored

Why this is right: in Deadlock the runtime joint positions come from the hero's animations; the model's bind pose
only defines the vertex -> bone binding.  So the fitted skeleton (same names, hierarchy and order as the hero) is
exported as the bind pose (its rest pose) and the mesh is never re-posed.  Joints keep the hero's axis
convention: a fitted joint is the hero joint rotated by the minimal rotation that aims its bone at the new child
position.

Everything works on bone FRAMES (:mod:`rig`) in the fit armature's space; positions of other objects are brought
into that space.  The fit armature lives in collection ``<code>_fit`` (``s2_kind`` "fit", ``s2_fit_hero`` = the
hero collection's name); its bones keep the hero's Blender names and ``s2_name``, and carry ``s2_default`` = the
hero LOCAL frame (relative to the parent frame, 16 floats) used by reset / report / mirror / match.

Blender keeps the mesh where it is while the pose is the rest pose, so editing the fit armature's rest pose never
moves a bound mesh: there is no unbind / rebind dance.
"""
from __future__ import annotations

import re

import bpy
from mathutils import Matrix, Quaternion, Vector

from . import exporter, groups, importer, rig, skin_tools

PROP_DEFAULT = "s2_default"
ATTR_FIT_HERO = "s2_fit_hero"
ATTR_MODEL_SCALE = "s2_model_scale"
FIT_SUFFIX = "_fit"
ORIGIN_EPS = 0.01          # metres: joints this close to the origin are world-origin helpers (they stay put)
SNAP_EPS = 0.005           # metres: root-level joints this close to a mapped joint follow it
AIM_EPS = 0.01             # metres: a mapped child this close to its parent gives no direction to aim at
BIND_METHODS = ("retarget", "hero_transfer", "auto")
__all__ = ["FitError", "BIND_METHODS", "create_fit_skeleton", "find_fit", "find_fit_root", "hero_group_of",
           "hero_codename", "ordered_joints", "default_worlds", "default_local", "compute_model_scale",
           "scale_model_to_hero", "resolve_mapping", "auto_fit", "move_joint_keep_children",
           "snap_joint_to_selection", "reset_joint", "reset_all", "mirror_fit", "toggle_fit_mode", "fit_report",
           "validate_fit_skeleton", "deform_joints", "transfer_weights_from_posed_hero", "bind_to_fit",
           "rebind_keep_weights", "apply_pose_as_rest", "match_hero_proportions", "attach_as_weapon",
           "add_all_influences", "write_frames", "rest_frames"]


class FitError(RuntimeError):
    pass


# --------------------------------------------------------------------------- frames
def ordered_joints(arm):
    """Bone names, parents first (the exporter's order)."""
    return skin_tools.hierarchy(arm)


def rest_frames(arm):
    """{bone name: rest frame (armature space)}."""
    return {b.name: rig.frame_of(b) for b in arm.data.bones}


def _parents(arm):
    return {b.name: (b.parent.name if b.parent is not None else None) for b in arm.data.bones}


def _children(arm):
    out = {}
    for b in rig.parent_first(list(arm.data.bones)):
        out.setdefault(b.name, [])
        if b.parent is not None:
            out.setdefault(b.parent.name, []).append(b.name)
    return out


def _s2(arm):
    return {b.name: rig.s2_name(b) for b in arm.data.bones}


def _compose(rot, pos):
    m = (rot.to_matrix() if isinstance(rot, Quaternion) else rot.to_3x3()).to_4x4()
    m.translation = Vector(pos)
    return m


def _rot(m):
    return m.to_3x3().normalized()


def _arc(a, b):
    """Shortest-arc rotation taking direction ``a`` to ``b`` (identity for degenerate input)."""
    if a.length < 1e-9 or b.length < 1e-9:
        return Quaternion()
    return a.normalized().rotation_difference(b.normalized())


def _to_fit(fit_arm, obj):
    """Matrix from ``obj``'s local space into the fit armature's space."""
    return fit_arm.matrix_world.inverted() @ obj.matrix_world


def default_local(bone):
    """Hero local frame of a fit bone (``s2_default``; falls back to its current local frame)."""
    v = bone.get(PROP_DEFAULT)
    if v is not None and len(v) == 16:
        return rig._unflat(v)
    f = rig.frame_of(bone)
    return rig.frame_of(bone.parent).inverted() @ f if bone.parent is not None else f


def default_worlds(arm):
    """{bone name: hero default frame (armature space)} of the fit armature."""
    out = {}
    for b in rig.parent_first(list(arm.data.bones)):
        loc = default_local(b)
        out[b.name] = out[b.parent.name] @ loc if b.parent is not None else loc
    return out


def _refresh_lengths(ebs, names):
    """Bones that point at a child (within ~5 degrees) get that child's distance as length (display only)."""
    for n in names:
        eb = ebs.get(n)
        if eb is None:
            continue
        y = eb.matrix.to_3x3().col[1].normalized()
        best, bd = None, 0.996
        for c in eb.children:
            d = c.head - eb.head
            if d.length < rig.MIN_LEN:
                continue
            dot = d.normalized().dot(y)
            if dot > bd:
                best, bd = d.length, dot
        if best is not None:
            eb.length = best


def write_frames(arm, frames, lengths=True):
    """Set the rest frames {bone name: Matrix (armature space)} in one edit-mode pass.  Children keep their frames
    (frames are absolute).  The pose is left alone."""
    if not frames:
        return
    with rig.edit_mode(arm) as ebs:
        for n, f in frames.items():
            eb = ebs.get(n)
            if eb is not None:
                rig.set_edit_frame(eb, f)
        if lengths:
            touched = set(frames)
            touched.update(ebs[n].parent.name for n in frames if n in ebs and ebs[n].parent is not None)
            _refresh_lengths(ebs, touched)


# --------------------------------------------------------------------------- create / find
def hero_codename(hero_col):
    c = groups.get_str(hero_col, groups.ATTR_CODE)
    if c:
        return c
    n = hero_col.name
    return n[:-5] if n.endswith("_hero") else n


def create_fit_skeleton(hero_col, name=None, replace=True):
    """Copy the hero armature into collection ``<codename>_fit``: same bones, names, hierarchy and order; the hero
    stays as the untouched reference.  Every bone gets ``s2_default`` (its hero local frame).

    Returns dict(collection, armature, joints (bone names), codename).
    """
    hero_arm = groups.armature_of(hero_col)
    if hero_arm is None:
        raise FitError("%s contains no armature." % hero_col.name)
    code = hero_codename(hero_col)
    cname = name or code + FIT_SUFFIX
    old = bpy.data.collections.get(cname)
    if old is not None:
        if not replace:
            raise FitError("%s already exists" % cname)
        groups.delete_group(old)
    col = groups.new_group(cname, "fit")
    groups.copy_hero_info(hero_col, col)
    if not col.get(groups.ATTR_CODE):
        col[groups.ATTR_CODE] = code
    col[ATTR_FIT_HERO] = hero_col.name
    arm = hero_arm.copy()
    arm.data = hero_arm.data.copy()
    arm.name = arm.data.name = cname
    arm.animation_data_clear()
    for c in list(arm.constraints):
        arm.constraints.remove(c)
    for pb in arm.pose.bones:
        for c in list(pb.constraints):
            pb.constraints.remove(c)
        pb.matrix_basis.identity()
    arm.show_in_front = True
    col.objects.link(arm)
    for b in arm.data.bones:
        f = rig.frame_of(b)
        loc = rig.frame_of(b.parent).inverted() @ f if b.parent is not None else f
        b[PROP_DEFAULT] = rig._flat(loc)
        try:
            b.color.palette = "THEME04"           # blue: tells the fit skeleton from the hero
        except (AttributeError, TypeError):
            pass
    bpy.context.view_layer.update()
    return {"collection": col, "armature": arm, "joints": ordered_joints(arm), "codename": code}


def find_fit(hero_col=None, codename=None):
    """The fit armature (of ``<codename>_fit``) or None."""
    code = codename or (hero_codename(hero_col) if hero_col is not None else None)
    cands = []
    if code:
        c = bpy.data.collections.get(code + FIT_SUFFIX)
        if c is not None:
            cands.append(c)
        c = groups.find_group("fit", code)
        if c is not None and c not in cands:
            cands.append(c)
    else:
        cands = [c for c in bpy.data.collections if groups.kind_of(c) == "fit"]
    for c in reversed(cands) if not code else cands:
        a = groups.armature_of(c)
        if a is not None:
            return a
    return None


find_fit_root = find_fit


def hero_group_of(fit_arm):
    """The hero collection a fit armature was copied from, or None."""
    for c in fit_arm.users_collection:
        h = c.get(ATTR_FIT_HERO)
        if h:
            return bpy.data.collections.get(h)
    col = groups.group_of(fit_arm)
    h = col.get(ATTR_FIT_HERO) if col is not None else None
    return bpy.data.collections.get(h) if h else None


# --------------------------------------------------------------------------- scale
def _skinned_meshes(col):
    return [m for m in groups.meshes_of(col) if groups.mesh_armature(m) is not None]


def compute_model_scale(custom_col, hero_col, bone_map=None):
    """Uniform scale factor (least squares on the heights of the mapped core joints), the custom armature and the
    core ``FitResult``."""
    from ..core import fitting
    bm = skin_tools.as_bone_map("valvebiped_to_deadlock" if bone_map is None else bone_map)
    src_arm = groups.armature_of(custom_col)
    if src_arm is None:
        raise FitError("%s has no skeleton to measure." % custom_col.name)
    hero_arm = groups.armature_of(hero_col)
    src, _n = exporter.collect_skeleton(src_arm, world=True)
    hero, _n = exporter.collect_skeleton(hero_arm, world=True)
    fit = fitting.compute_fit(src, hero, bm, rotate_z=0.0)
    return float(fit.scale), src_arm, fit


def scale_model_to_hero(custom_col, hero_col, bone_map=None, apply=True):
    """Uniformly scale the custom model (meshes AND its skeleton, about the ground below its root bone) so its
    mapped joint heights match the hero's.  Never non-uniform, never re-poses; weights are kept.  Returns the
    factor (1.0 = nothing to do)."""
    factor, src_arm, _fit = compute_model_scale(custom_col, hero_col, bone_map)
    if not apply or abs(factor - 1.0) < 1e-4:
        return factor
    root = ordered_joints(src_arm)[0]
    rp = src_arm.matrix_world @ rig.frame_of(src_arm.data.bones[root]).translation
    pivot = Vector((rp.x, rp.y, 0.0))
    done = set()
    for m in groups.meshes_of(custom_col):
        if m.data.name in done:
            continue
        done.add(m.data.name)
        mw = m.matrix_world
        inv = mw.inverted()
        co = [inv @ (pivot + (mw @ v.co - pivot) * factor) for v in m.data.vertices]
        m.data.vertices.foreach_set("co", [c for p in co for c in p])
        m.data.update()
    amw = src_arm.matrix_world
    ainv = amw.inverted()
    frames = {}
    for b in src_arm.data.bones:
        f = rig.frame_of(b)
        w = amw @ f.translation
        nf = f.copy()
        nf.translation = ainv @ (pivot + (w - pivot) * factor)
        frames[b.name] = nf
    with rig.edit_mode(src_arm) as ebs:
        for n, f in frames.items():
            eb = ebs[n]
            ln = eb.length
            rig.set_edit_frame(eb, f)
            eb.length = max(ln * factor, rig.MIN_LEN)
    prev = float(groups.get_str(custom_col, ATTR_MODEL_SCALE, "1.0") or 1.0)
    groups.set_str(custom_col, ATTR_MODEL_SCALE, repr(prev * factor))
    return factor


# --------------------------------------------------------------------------- auto fit
def resolve_mapping(fit_arm, source_arm, bone_map):
    """{fit bone: source bone} for every hero bone of ``bone_map`` found in both skeletons."""
    fit_idx = skin_tools.bone_index(fit_arm)
    lowmap = {}
    for k, v in (bone_map or {}).items():
        if v:
            for key in skin_tools._keys(k):
                lowmap.setdefault(key, v)
    out = {}
    for b in rig.parent_first(list(source_arm.data.bones)):
        for key in skin_tools._keys(b.name, rig.s2_name(b)):
            tgt = lowmap.get(key)
            if not tgt:
                continue
            fj = next((fit_idx[k] for k in skin_tools._keys(tgt) if k in fit_idx), None)
            if fj and fj not in out:
                out[fj] = b.name
                break
    return out


_AIM_PRIORITY = ("middle", "spine", "neck")


def _mapped_descendants(j, mapped, children):
    out = []
    for c in children.get(j, []):
        if c in mapped:
            out.append(c)
        else:
            out += _mapped_descendants(c, mapped, children)
    return out


def _pick_aim(j, mapped, D, children, s2):
    cands = _mapped_descendants(j, mapped, children)
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    for word in _AIM_PRIORITY:
        for c in cands:
            if word in s2[c].lower():
                return c
    return min(cands, key=lambda c: (D[c] - D[j]).length)


def auto_fit(fit_arm, custom_arm, bone_map, scale_model=None):
    """Place the hero joints of ``fit_arm`` onto the custom skeleton ``custom_arm``.

    * every hero joint that ``bone_map`` ({source name: hero name}) maps goes to the position of its source joint
      and is aimed at its mapped child with the MINIMAL rotation (hero axis convention kept);
    * every other joint (twist, helpers, end bones, fingers, cloth, props ...) is placed relative to its nearest
      mapped ancestor: the hero's default offset, rotated and scaled with that ancestor's segment;
    * root-level joints stay where the hero has them (root_motion at the origin), unless they sit exactly on a
      mapped joint, in which case they follow it.

    ``scale_model``: optional custom collection to scale uniformly to the hero first.
    Returns dict(mapped, unmapped, mapping {hero name: source bone}, scale).
    """
    scale = 1.0
    if scale_model is not None:
        hero = hero_group_of(fit_arm)
        if hero is None:
            raise FitError("the fit skeleton has no hero reference to scale to")
        scale = scale_model_to_hero(scale_model, hero, bone_map)
    bm = skin_tools.as_bone_map(bone_map)
    joints = ordered_joints(fit_arm)
    par, children, s2 = _parents(fit_arm), _children(fit_arm), _s2(fit_arm)
    mapping = resolve_mapping(fit_arm, custom_arm, bm)
    if len(mapping) < 2:
        raise FitError("the bone map matches fewer than 2 joints of the custom skeleton (%d)." % len(mapping))
    dw = default_worlds(fit_arm)
    D = {j: dw[j].translation.copy() for j in joints}
    mapped = set(mapping)
    to_fit = _to_fit(fit_arm, custom_arm)
    F = {j: to_fit @ rig.frame_of(custom_arm.data.bones[s]).translation for j, s in mapping.items()}
    ident = (Quaternion(), 1.0)

    # --- frames (rotation q, scale r) of the mapped joints
    frame = {}
    for j in joints:
        if j not in mapped:
            continue
        aim = _pick_aim(j, mapped, D, children, s2)
        # a child sitting on this joint gives no direction: aim further down that branch
        hops = 0
        while aim is not None and (F[aim] - F[j]).length < AIM_EPS and hops < 8:
            aim = _pick_aim(aim, mapped, D, children, s2)
            hops += 1
        if aim is not None and (F[aim] - F[j]).length > 1e-8 and (D[aim] - D[j]).length > 1e-8:
            frame[j] = (_arc(D[aim] - D[j], F[aim] - F[j]), (F[aim] - F[j]).length / (D[aim] - D[j]).length)
            continue
        a = par[j]
        while a is not None and a not in mapped:
            a = par[a]
        if a is not None and (F[j] - F[a]).length > 1e-8 and (D[j] - D[a]).length > 1e-8:
            frame[j] = (_arc(D[j] - D[a], F[j] - F[a]), (F[j] - F[a]).length / (D[j] - D[a]).length)
        else:
            frame[j] = ident

    # --- unmapped joints follow their anchor (nearest mapped ancestor / snapped root-level joint)
    anchor = {}
    for j in joints:
        if j in mapped:
            anchor[j] = j
            continue
        p = par[j]
        if D[j].length < ORIGIN_EPS:                 # world-origin helpers (weapon targets, props): stay put
            F[j] = D[j]
            frame[j] = ident
            anchor[j] = j
            continue
        if p is None or p not in anchor:
            near = None
            for m in mapped:
                dm = (D[m] - D[j]).length
                if dm < SNAP_EPS and (near is None or dm < (D[near] - D[j]).length):
                    near = m
            if near is not None:
                F[j] = F[near]
                anchor[j] = near
                continue
            F[j] = D[j]
            frame[j] = ident
            anchor[j] = j
            continue
        a = anchor[p]
        if a == p and p not in mapped and p not in frame:
            frame[p] = ident
        q, r = frame[a]
        F[j] = F[a] + (q @ (D[j] - D[a])) * r
        anchor[j] = a

    # --- orientations: hero default rotated by the anchor's minimal rotation
    out = {}
    for j in joints:
        q, _r = frame.get(anchor[j], ident)
        out[j] = _compose(q.to_matrix() @ _rot(dw[j]), F[j])
    write_frames(fit_arm, out)
    return {"mapped": len(mapped), "unmapped": len(joints) - len(mapped),
            "mapping": {s2[j]: s for j, s in mapping.items()}, "scale": scale}


# --------------------------------------------------------------------------- manual helpers
def _bone_name(arm, joint):
    if joint is None:
        act = arm.data.bones.active
        if act is None:
            raise FitError("Select the bone to move.")
        return act.name
    if joint in arm.data.bones:
        return joint
    for b in arm.data.bones:
        if rig.s2_name(b) == joint:
            return b.name
    raise FitError("bone not found: %s" % joint)


def move_joint_keep_children(arm, joint, new_pos, new_rot=None, keep_children=True):
    """Put ``joint`` at ``new_pos`` (armature space; optionally with a new rotation) WITHOUT moving its children
    (``keep_children=False`` moves the whole branch along)."""
    j = _bone_name(arm, joint)
    fr = rest_frames(arm)
    rot = new_rot if new_rot is not None else _rot(fr[j])
    out = {j: _compose(rot, new_pos)}
    if not keep_children:
        delta = Vector(new_pos) - fr[j].translation
        stack = list(_children(arm).get(j, []))
        kids = _children(arm)
        while stack:
            c = stack.pop()
            f = fr[c].copy()
            f.translation = f.translation + delta
            out[c] = f
            stack.extend(kids.get(c, []))
    write_frames(arm, out)
    return out[j].translation.copy()


def _selection_center(fit_arm, meshes=None):
    objs = meshes if meshes is not None else [o for o in bpy.context.view_layer.objects
                                              if o.type == "MESH" and (o.select_get() or o.mode == "EDIT")]
    pts = []
    for o in objs:
        if o.mode == "EDIT":
            o.update_from_editmode()
        m = _to_fit(fit_arm, o)
        pts += [m @ v.co for v in o.data.vertices if v.select]
    if not pts:
        raise FitError("Select vertices, edges or faces on the model first.")
    return sum(pts, Vector()) / len(pts), len(pts)


def _aim_child(arm, j):
    """Main child of ``j``: the child whose default offset is longest."""
    best, bl = None, -1.0
    for c in _children(arm).get(j, []):
        ln = default_local(arm.data.bones[c]).translation.length
        if ln > bl:
            best, bl = c, ln
    return best


def snap_joint_to_selection(fit_arm, joint=None, meshes=None, keep_children=True, aim=True):
    """Move ``joint`` (default: the active bone) to the centre of the selected vertices (of ``meshes``, default
    every mesh in edit mode / selected).  ``aim``: re-aim the joint and its parent at their children with the
    minimal rotation.  Returns the new position (armature space)."""
    j = _bone_name(fit_arm, joint)
    center, _n = _selection_center(fit_arm, meshes)
    fr = rest_frames(fit_arm)
    p = _parents(fit_arm)[j]
    old_pos = fr[j].translation.copy()
    aim_c = _aim_child(fit_arm, j)
    out = {}
    rot_j = _rot(fr[j])
    if aim:
        if p is not None and _aim_child(fit_arm, p) == j:
            pp = fr[p].translation
            q = _arc(old_pos - pp, center - pp)
            out[p] = _compose(q.to_matrix() @ _rot(fr[p]), pp)
        if aim_c:
            oc = fr[aim_c].translation
            rot_j = _arc(oc - old_pos, oc - center).to_matrix() @ rot_j
    out[j] = _compose(rot_j, center)
    if not keep_children:
        kids = _children(fit_arm)
        stack = list(kids.get(j, []))
        delta = center - old_pos
        while stack:
            c = stack.pop()
            f = fr[c].copy()
            f.translation = f.translation + delta
            out[c] = f
            stack.extend(kids.get(c, []))
    write_frames(fit_arm, out)
    return center


def reset_joint(fit_arm, joint, children=False):
    """Back to the hero default local frame (relative to the parent's current frame)."""
    j = _bone_name(fit_arm, joint)
    fr = rest_frames(fit_arm)
    par = _parents(fit_arm)
    todo = [j]
    if children:
        kids = _children(fit_arm)
        order = ordered_joints(fit_arm)
        sub, stack = set(), [j]
        while stack:
            c = stack.pop()
            sub.add(c)
            stack.extend(kids.get(c, []))
        todo = [n for n in order if n in sub]
    out = {}
    for n in todo:
        p = par[n]
        pf = out.get(p, fr.get(p)) if p is not None else Matrix.Identity(4)
        out[n] = pf @ default_local(fit_arm.data.bones[n])
    write_frames(fit_arm, out)
    return j


def reset_all(fit_arm):
    return reset_joint(fit_arm, ordered_joints(fit_arm)[0], children=True)


def mirror_fit(fit_arm=None, side="L->R"):
    """Mirror the fitted positions and orientations across X=0 (Blender: the hero's left is +X) using ``_L`` /
    ``_R`` name pairs (``"L->R"`` copies the left side onto the right).  The hero defaults decide each target
    joint's own axis convention (the fitted DELTA rotation is mirrored).  Returns the number of joints written."""
    if fit_arm is None:
        fit_arm = find_fit()
        if fit_arm is None:
            raise FitError("no fit skeleton in the scene")
    joints = ordered_joints(fit_arm)
    s2 = _s2(fit_arm)
    idx = {s2[j]: j for j in joints}
    dw = default_worlds(fit_arm)
    fr = rest_frames(fit_arm)
    src_side = "L" if side.upper().startswith("L") else "R"
    S = Matrix.Diagonal((-1.0, 1.0, 1.0))
    out = {}
    for j in joints:
        nm = s2[j]
        if nm.split("_").count(src_side) != 1:
            continue
        other = skin_tools.mirror_name(nm)
        dst = idx.get(other) if other else None
        if dst is None:
            continue
        delta = _rot(fr[j]) @ _rot(dw[j]).inverted()          # world delta from the hero default
        rot = (S @ delta @ S) @ _rot(dw[dst])
        p = fr[j].translation
        out[dst] = _compose(rot, (-p.x, p.y, p.z))
    write_frames(fit_arm, out)
    return len(out)


def toggle_fit_mode(fit_arm, enable=None, hero_col=None):
    """Fit armature drawn in front of the model; the hero reference hidden while fitting.  Returns the state."""
    if enable is None:
        enable = not fit_arm.show_in_front
    fit_arm.show_in_front = bool(enable)
    hero_col = hero_col or hero_group_of(fit_arm)
    if hero_col is not None:
        def find(lc):
            if lc.collection == hero_col:
                return lc
            for c in lc.children:
                r = find(c)
                if r is not None:
                    return r
            return None
        lc = find(bpy.context.view_layer.layer_collection)
        if lc is not None:
            lc.hide_viewport = bool(enable)
    return bool(enable)


def fit_report(fit_arm, bone_map=None, source_arm=None, min_dist=1e-5):
    """Per joint distance (metres) hero default -> fitted position.  Returns (rows, text); rows are
    ``(hero name, distance, mapped)`` sorted by name (``mapped`` only with ``bone_map`` + ``source_arm``)."""
    joints = ordered_joints(fit_arm)
    dw = default_worlds(fit_arm)
    fr = rest_frames(fit_arm)
    s2 = _s2(fit_arm)
    mapped = set()
    if bone_map is not None and source_arm is not None:
        mapped = set(resolve_mapping(fit_arm, source_arm, skin_tools.as_bone_map(bone_map)))
    rows = sorted(((s2[j], (fr[j].translation - dw[j].translation).length, j in mapped) for j in joints),
                  key=lambda r: r[0])
    moved = [r for r in rows if r[1] > min_dist]
    lines = ["Fit report: %d joints, %d moved, %d mapped" % (len(rows), len(moved), len(mapped))]
    for nm, d, m in sorted(moved, key=lambda r: -r[1]):
        lines.append("  %-28s %7.2f cm%s" % (nm, d * 100.0, "   (mapped)" if m else ""))
    return rows, "\n".join(lines)


def validate_fit_skeleton(fit_arm, hero_col):
    """Errors (list of str) when the fit skeleton differs from the hero's: missing / renamed / reparented bones
    or a different bone order (the hero's bones must be exported exactly as the hero has them).

    Added bones are fine when they are marked as such (``s2_extra``, what the physics tools make), hang from a
    hero bone and have a Source-safe name: nothing animates them, so the game leaves them to the cloth solver.
    """
    from . import physics
    hero_arm = groups.armature_of(hero_col) if not isinstance(hero_col, bpy.types.Object) else hero_col
    hb = rig.parent_first(list(hero_arm.data.bones))
    allb = rig.parent_first(list(fit_arm.data.bones))
    hnames = [rig.s2_name(b) for b in hb]
    hs = set(hnames)
    extra = [b for b in allb if physics.is_extra(b) and rig.s2_name(b) not in hs]
    extra_names = {b.name for b in extra}
    fb = [b for b in allb if b.name not in extra_names]
    fnames = [rig.s2_name(b) for b in fb]
    fs = set(fnames)
    errs = ["Fit skeleton: hero bone '%s' is missing or renamed." % n for n in hnames if n not in fs]
    errs += ["Fit skeleton: bone '%s' does not exist in the hero (renamed or extra)." % n for n in fnames
             if n not in hs]
    seen = set(n.lower() for n in hnames)
    for b in extra:
        nm = rig.s2_name(b)
        if b.parent is None:
            errs.append("Fit skeleton: added bone '%s' has no parent (it must hang from a hero bone)." % nm)
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", nm):
            errs.append("Fit skeleton: added bone '%s' needs a plain name (letters, digits, _)." % nm)
        if nm.lower() in seen:
            errs.append("Fit skeleton: two bones are called '%s'." % nm)
        seen.add(nm.lower())
    for b in fb:
        if b.parent is not None and b.parent.name in extra_names:
            errs.append("Fit skeleton: hero bone '%s' is parented to the added bone '%s'." % (
                rig.s2_name(b), rig.s2_name(b.parent)))
    if errs:
        return errs
    hpar = {rig.s2_name(b): (rig.s2_name(b.parent) if b.parent is not None else None) for b in hb}
    for b in fb:
        nm = rig.s2_name(b)
        pn = rig.s2_name(b.parent) if b.parent is not None else None
        if hpar[nm] != pn:
            errs.append("Fit skeleton: '%s' is parented to '%s' but the hero parents it to '%s'." % (nm, pn, hpar[nm]))
    if not errs and hnames != fnames:
        errs.append("Fit skeleton: bone order differs from the hero's.")
    return errs


# --------------------------------------------------------------------------- binding
def _clean_copy(obj, collection, suffix="_retargeted"):
    """Unskinned copy of mesh ``obj`` with its world transform baked into the vertices."""
    dup = obj.copy()
    dup.data = obj.data.copy()
    dup.name = obj.name + suffix
    dup.animation_data_clear()
    for md in [m for m in dup.modifiers if m.type == "ARMATURE"]:
        dup.modifiers.remove(md)
    collection.objects.link(dup)
    _bake_transform(dup)
    return dup


def _bake_transform(obj):
    mw = obj.matrix_world.copy()
    obj.parent = None
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    obj.data.transform(mw, shape_keys=True)
    obj.matrix_world = Matrix.Identity(4)
    obj.data.update()


def _hero_donor_mesh(hero_col):
    best, bn = None, -1
    for m in groups.meshes_of(hero_col):
        nm = (m.get(importer.MESH_PROP) or m.name).lower()
        if "weapon" in nm or groups.mesh_armature(m) is None or not m.data.polygons:
            continue
        if len(m.data.vertices) > bn:
            best, bn = m, len(m.data.vertices)
    return best


def transfer_weights_from_posed_hero(meshes, fit_arm, hero_col, max_influences=4):
    """Deform the hero body onto the fitted joints (linear blend skinning, the hero itself is not touched), then
    give every vertex of ``meshes`` the weights of the closest point of that posed body (blended over the face's
    vertices).  Returns ``{mesh name: per_vertex [[(fit bone, w)]]}``."""
    donor = _hero_donor_mesh(hero_col)
    if donor is None:
        raise FitError("The hero has no skinned body mesh to copy weights from.")
    hero_arm = groups.mesh_armature(donor)
    fit_by_s2 = {rig.s2_name(b): b.name for b in fit_arm.data.bones}
    hmw, fmw = hero_arm.matrix_world, fit_arm.matrix_world
    ffr = rest_frames(fit_arm)
    M, hero_to_fit = {}, {}
    for b in rig.parent_first(list(hero_arm.data.bones)):
        fj = fit_by_s2.get(rig.s2_name(b))
        hero_to_fit[b.name] = fj
        if fj is not None:
            M[b.name] = (fmw @ ffr[fj]) @ (hmw @ rig.frame_of(b)).inverted()
        else:
            M[b.name] = M[b.parent.name] if b.parent is not None else Matrix.Identity(4)
    dmw = donor.matrix_world
    dw = skin_tools.read_weights(donor)
    posed = []
    for v, d in zip(donor.data.vertices, dw):
        p = dmw @ v.co
        acc, tot = Vector(), 0.0
        for g, w in d.items():
            if g in M:
                acc += (M[g] @ p) * w
                tot += w
        posed.append(acc / tot if tot > 0 else p)
    fit_w = []
    for d in dw:
        out = {}
        for g, w in d.items():
            fj = hero_to_fit.get(g)
            if fj is not None:
                out[fj] = out.get(fj, 0.0) + w
        fit_w.append(out)
    result = {}
    for m in meshes:
        pts = [m.matrix_world @ v.co for v in m.data.vertices]
        result[m.name] = skin_tools._surface_weights(donor, fit_w, pts, max_influences, donor_points=posed)
    return result


_NON_DEFORM = re.compile(r"(_helper|_AIM|_TWIST|NOTWIST|IKTARGET|^attach|weapon|^prop_|^root_motion|scapulaAim|"
                         r"_end(_|$)|_tag|^jar|^muzzle|bracelet|backpack)", re.I)


def deform_joints(fit_arm):
    """Fit bones that make sense as skin influences for an automatic bind (no helpers / props / end bones)."""
    s2 = _s2(fit_arm)
    return [j for j in ordered_joints(fit_arm) if not _NON_DEFORM.search(s2[j])]


def _has_weights(obj):
    return any(d for d in skin_tools.read_weights(obj))


def bind_to_fit(meshes, fit_arm, method="retarget", bone_map="valvebiped_to_deadlock", hero_col=None,
                max_influences=4, copy=True, collection=None):
    """Bind meshes to the fitted skeleton WITHOUT touching the authored shape.

    * ``"retarget"``: the artist's weights from the model's own skeleton, summed through ``bone_map``.  Meshes
      without weights fall back to ``"hero_transfer"``.
    * ``"hero_transfer"``: weights of the closest point of the hero body deformed onto the fitted joints.
    * ``"auto"``: Blender's automatic weights from the deform bones (for unweighted meshes).

    ``copy=True`` makes ``<mesh>_retargeted`` copies in ``collection`` (default: the fit armature's collection);
    the originals stay as the authored reference.  World transforms are baked into the vertices.  Max 4
    influences, normalized.  Returns dict(meshes, method, fallbacks).
    """
    if method not in BIND_METHODS:
        raise FitError("unknown bind method %r (use one of %s)" % (method, ", ".join(BIND_METHODS)))
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bm = skin_tools.as_bone_map(bone_map)
    col = collection or groups.group_of(fit_arm) or fit_arm.users_collection[0]
    objs = []
    for m in meshes:
        if m.type == "MESH" and m not in objs:
            objs.append(m)
    out, fallbacks, transfer = [], [], []
    for m in objs:
        if method == "retarget" and _has_weights(m):
            pv, _jm, fb = skin_tools.compute_retargeted_weights(m, bm, fit_arm, max_influences)
            fallbacks += list(fb)
            tgt = _clean_copy(m, col) if copy else m
            if not copy:
                for md in [x for x in m.modifiers if x.type == "ARMATURE"]:
                    m.modifiers.remove(md)
                _bake_transform(m)
            skin_tools.apply_vertex_weights(tgt, pv, fit_arm, max_influences)
            out.append(tgt)
        elif method == "auto":
            tgt = _clean_copy(m, col) if copy else m
            if not copy:
                _bake_transform(m)
            skin_tools.auto_weights(tgt, fit_arm, deform_joints(fit_arm), max_influences)
            out.append(tgt)
        else:
            transfer.append(m)
    if transfer:
        hero_col = hero_col or hero_group_of(fit_arm)
        if hero_col is None:
            raise FitError("hero_transfer needs the hero collection (pass hero_col=...)")
        targets = []
        for m in transfer:
            if copy:
                targets.append(_clean_copy(m, col))
            else:
                for md in [x for x in m.modifiers if x.type == "ARMATURE"]:
                    m.modifiers.remove(md)
                _bake_transform(m)
                targets.append(m)
        pvs = transfer_weights_from_posed_hero(targets, fit_arm, hero_col, max_influences)
        for tgt in targets:
            skin_tools.apply_vertex_weights(tgt, pvs[tgt.name], fit_arm, max_influences)
            out.append(tgt)
    return {"meshes": out, "method": method, "fallbacks": sorted(set(str(f) for f in fallbacks))}


def apply_pose_as_rest(arm):
    """The current pose becomes the rest pose (bone frames = posed frames) and the pose is cleared, so bound
    meshes return to their authored shape.  Returns the number of bones that moved."""
    moved = 0
    frames = {}
    for pb in arm.pose.bones:
        f = rig.pose_frame(pb)
        frames[pb.name] = f
        r = rig.frame_of(pb.bone)
        if any(abs(f[i][k] - r[i][k]) > 1e-6 for i in range(4) for k in range(4)):
            moved += 1
    if moved:
        write_frames(arm, frames)
    skin_tools.go_to_bind_pose(arm)
    return moved


def rebind_keep_weights(mesh_or_arm, max_influences=None):
    """"Rebind (keep weights)": after bones were moved in pose mode, make the current pose the bind (rest) pose,
    keeping every weight; the mesh returns to its authored shape.  ``max_influences`` also prunes the weights.
    Returns the armature."""
    arm = mesh_or_arm if mesh_or_arm.type == "ARMATURE" else groups.mesh_armature(mesh_or_arm)
    if arm is None:
        raise FitError("%s is not bound to an armature" % mesh_or_arm.name)
    apply_pose_as_rest(arm)
    if max_influences and mesh_or_arm.type == "MESH":
        skin_tools.prune_and_normalize(mesh_or_arm, max_influences, 0.0)
    return arm


def match_hero_proportions(meshes, fit_arm):
    """Give the bound model the hero's bone lengths, so its parts stay joined in game.

    In Deadlock every joint lands where the hero's animation clips put it, so a joint fitted further from (or
    closer to) its parent than the hero's own joint pulls apart (or squashes) the parts around it.  This puts every
    fit joint back at the hero's distance from its parent (keeping the fitted orientations) and reshapes the
    meshes to match: each skinned part follows its joint and is stretched along its bone up to the next weighted
    joint, and each part's start is carried onto its parent part, so neighbouring parts keep touching.  The rest
    pose becomes that target pose; weights are unchanged.  Returns the number of joints that moved.
    """
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    joints = ordered_joints(fit_arm)
    par, children, s2 = _parents(fit_arm), _children(fit_arm), _s2(fit_arm)
    objs = []
    for m in meshes:
        if m.type == "MESH" and m not in objs and groups.mesh_armature(m) == fit_arm:
            objs.append(m)
    if not objs:
        raise FitError("no meshes bound to %s to reshape: bind the model first" % fit_arm.name)
    fw = rest_frames(fit_arm)
    bones = fit_arm.data.bones
    # added bones have no hero length to match
    extra = {j for j in joints if bones[j].get("s2_extra")}
    # target pose: the fitted orientations with the hero's local translations (what the game does at runtime)
    tw = {}
    for j in joints:
        p = par[j]
        local = fw[p].inverted() @ fw[j] if p is not None else fw[j].copy()
        if j not in extra:
            local.translation = default_local(bones[j]).translation
        tw[j] = tw[p] @ local if p is not None else local

    recs = {m.name: skin_tools.read_weights(m) for m in objs}
    weighted = set()
    for rec in recs.values():
        for d in rec:
            weighted.update(g for g, w in d.items() if w > 1e-4)
    F = {j: fw[j].translation.copy() for j in joints}
    seg = {}           # joint -> (inverse fit frame, local end now, local end after)
    aimable = weighted - extra
    for j in joints:
        inv = fw[j].inverted()
        e = _pick_aim(j, aimable, F, children, s2) if j in aimable else None
        if e is None:
            seg[j] = (inv, None, None)
            continue
        d = inv @ F[e]
        d2 = tw[j].inverted() @ tw[e].translation
        seg[j] = (inv, d, d2) if d.length > 1e-8 else (inv, None, None)

    # a part's start must stay on the part it hangs from: when the chain between them has unweighted joints (a
    # clavicle between the torso and a sleeve) or branches off (legs off the pelvis), the hero's joint can sit
    # elsewhere than where the parent part carries the fitted joint.  The part's start is shifted onto its parent
    # part, fading out towards its far end (so the far end still meets the next joint).
    shift = {}
    zero = Vector()

    def _carry(j, p):
        inv, d, d2 = seg[j]
        lp = inv @ p
        k = 0.0
        if d is not None:
            k = max(0.0, min(1.0, lp.dot(d) / d.dot(d)))
            lp = lp + (d2 - d) * k
        return tw[j] @ lp + shift.get(j, zero) * (1.0 - k)

    for j in joints:
        if j in extra:
            # an added bone follows the part it hangs from
            p = par[j]
            if p in extra:
                tw[j] = tw[p] @ (fw[p].inverted() @ fw[j])
                continue
            a = p
            while a is not None and a not in weighted:
                a = par[a]
            if a is not None:
                tw[j].translation = _carry(a, F[j])
            continue
        if j not in weighted:
            continue
        a = par[j]
        while a is not None and a not in weighted:
            a = par[a]
        if a is not None:
            shift[j] = _carry(a, F[j]) - tw[j].translation

    new_points = {}
    for m in objs:
        to_fit = _to_fit(fit_arm, m)
        back = to_fit.inverted()
        rec = recs[m.name]
        out = []
        for v, d in zip(m.data.vertices, rec):
            p = to_fit @ v.co
            acc, tot = Vector(), 0.0
            for g, w in d.items():
                if w <= 0.0 or g not in seg:
                    continue
                acc += _carry(g, p) * w
                tot += w
            out.append(back @ (acc / tot) if tot > 0 else v.co.copy())
        new_points[m.name] = out

    moved = 0
    for j in joints:
        p = par[j]
        cur = (fw[p].inverted() @ fw[j]).translation if p is not None else fw[j].translation
        if (cur - default_local(bones[j]).translation).length > 1e-6:
            moved += 1
    write_frames(fit_arm, tw)
    for m in objs:
        me = m.data
        pts = new_points[m.name]
        if me.shape_keys:
            for kb in me.shape_keys.key_blocks:
                for v, np_ in zip(me.vertices, pts):
                    kb.data[v.index].co = kb.data[v.index].co + (np_ - v.co)
        me.vertices.foreach_set("co", [c for p in pts for c in p])
        me.update()
    return moved


def _grip_point(meshes, hand_pos, fit_arm):
    """Where a hand holds a stick-like prop: the point of its long axis (bounding box) nearest to ``hand_pos``."""
    pts = []
    for m in meshes:
        mw = _to_fit(fit_arm, m)
        pts += [mw @ v.co for v in m.data.vertices]
    lo = Vector(tuple(min(p[i] for p in pts) for i in range(3)))
    hi = Vector(tuple(max(p[i] for p in pts) for i in range(3)))
    c = (lo + hi) * 0.5
    ext = hi - lo
    axis = max(range(3), key=lambda i: ext[i])
    g = c.copy()
    g[axis] = max(lo[axis], min(hi[axis], hand_pos[axis]))
    return g


def attach_as_weapon(meshes, fit_arm, hand="hand_R", grip=None):
    """Make ``meshes`` (a staff, a sword ...) the hero's weapon: moved so the grip sits on the hero's ``weapon``
    bone and skinned 100% to it, so the game puts it in the hero's weapon hand.  ``grip``: position on the prop
    (armature space) to hold it by (default: the point of its long axis nearest the fitted ``hand``).
    Returns the weapon bone name."""
    s2 = _s2(fit_arm)
    idx = {v: k for k, v in s2.items()}
    wj = idx.get("weapon")
    if not wj:
        raise FitError("this hero has no 'weapon' bone")
    objs = [m for m in meshes if m.type == "MESH"]
    if not objs:
        raise FitError("select the prop's meshes")
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    fr = rest_frames(fit_arm)
    if grip is None:
        hj = idx.get(hand)
        hp = fr[hj].translation if hj else Vector()
        grip = _grip_point(objs, hp, fit_arm)
    delta = fr[wj].translation - Vector(grip)
    for m in objs:
        for md in [x for x in m.modifiers if x.type == "ARMATURE"]:
            m.modifiers.remove(md)
        local = _to_fit(fit_arm, m).inverted().to_3x3() @ delta
        co = [v.co + local for v in m.data.vertices]
        m.data.vertices.foreach_set("co", [c for p in co for c in p])
        m.data.update()
        importer.set_weights(m, [[(wj, 1.0)]] * len(m.data.vertices))
        importer.bind(m, fit_arm)
    return wj


def add_all_influences(mesh, fit_arm, lock_weight=False):
    """Add every fit bone as an (empty) vertex group so the artist can paint onto any bone.  Returns #added."""
    have = {g.name for g in mesh.vertex_groups}
    add = [j for j in ordered_joints(fit_arm) if j not in have]
    for j in add:
        g = mesh.vertex_groups.new(name=j)
        g.lock_weight = bool(lock_weight)
    return len(add)
