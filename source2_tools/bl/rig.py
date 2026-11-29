"""Source joints on Blender bones.

A Source joint is a frame (position + orientation).  A Blender bone must point along its own Y axis, which the
Source frame usually doesn't.  So every bone stores a constant offset ``B`` (``s2_offset``, 16 floats) with

    bone.matrix_local = frame @ B          frame = bone.matrix_local @ B^-1

``B`` is chosen once, when the bone is created, so the bone points at its main child.  Every tool works on
*frames* (``frame_of``, ``set_frame``, ``pose_frame``), so exported bind poses and animations are the exact
Source transforms however the bones are drawn.  Skinning is unaffected: ``B`` cancels in pose @ rest^-1.

All matrices are armature space.  Bones also carry ``s2_name`` (the Source bone name).
"""
from __future__ import annotations

import contextlib

import bpy
from mathutils import Matrix, Vector

PROP_NAME = "s2_name"
PROP_OFFSET = "s2_offset"
MIN_LEN = 0.004          # metres: Blender deletes zero-length bones
LEAF_LEN = 0.03


# --------------------------------------------------------------------------- names / offsets
def s2_name(bone) -> str:
    return bone.get(PROP_NAME) or bone.name


def _flat(m: Matrix):
    return [m[r][c] for r in range(4) for c in range(4)]


def _unflat(v) -> Matrix:
    return Matrix([list(v[0:4]), list(v[4:8]), list(v[8:12]), list(v[12:16])])


def offset_of(bone) -> Matrix:
    v = bone.get(PROP_OFFSET)
    return _unflat(v) if v is not None and len(v) == 16 else Matrix.Identity(4)


def set_offset(bone, m: Matrix):
    bone[PROP_OFFSET] = _flat(m)


# --------------------------------------------------------------------------- frames
def frame_of(bone) -> Matrix:
    """Rest frame (armature space) of a Bone or EditBone."""
    m = bone.matrix_local if hasattr(bone, "matrix_local") else bone.matrix
    return m @ offset_of(bone).inverted()


def pose_frame(pbone) -> Matrix:
    """Current posed frame (armature space) of a PoseBone."""
    return pbone.matrix @ offset_of(pbone.bone).inverted()


def bone_matrix(frame: Matrix, offset: Matrix) -> Matrix:
    return frame @ offset


def aim_offset(frame: Matrix, target=None) -> Matrix:
    """Offset ``B`` making the bone's Y axis point from the frame's origin at ``target`` (armature space);
    without a target (leaf) the bone follows the frame's X axis (Valve convention)."""
    rot = frame.to_3x3().normalized()
    y = None
    if target is not None:
        d = Vector(target) - frame.translation
        if d.length > 1e-6:
            y = (rot.transposed() @ d).normalized()
    if y is None:
        y = Vector((1.0, 0.0, 0.0))
    a = Vector((0.0, 0.0, 1.0)) if abs(y.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    z = (a - y * a.dot(y)).normalized()
    x = y.cross(z).normalized()
    b = Matrix((x, y, z)).transposed()          # columns = bone axes in frame coordinates
    return b.to_4x4()


def main_child(i, children, positions, descendants):
    """Index of the child a bone should point at: the one with the most descendants, not on top of it."""
    best, best_n = None, -1
    for c in children.get(i, []):
        if (positions[c] - positions[i]).length < 1e-5:
            continue
        if descendants[c] > best_n:
            best, best_n = c, descendants[c]
    return best


# --------------------------------------------------------------------------- edit mode
@contextlib.contextmanager
def edit_mode(arm_obj):
    """Enter edit mode on ``arm_obj`` (works in background mode too) and restore the previous state."""
    vl = bpy.context.view_layer
    prev_active = vl.objects.active
    prev_mode = arm_obj.mode
    hidden = arm_obj.hide_get()
    if hidden:
        arm_obj.hide_set(False)
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    vl.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        yield arm_obj.data.edit_bones
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
        if prev_mode == "POSE":
            bpy.ops.object.mode_set(mode="POSE")
            bpy.ops.object.mode_set(mode="OBJECT")
        if hidden:
            arm_obj.hide_set(True)
        if prev_active is not None and prev_active.name in vl.objects:
            vl.objects.active = prev_active


def build_bones(arm_obj, specs):
    """Create bones from ``specs`` = [(name, parent index or -1, frame Matrix (armature space), s2 name)] in
    order (parents first).  Bones point at their main child.  Returns the Blender bone names in order."""
    n = len(specs)
    pos = [s[2].translation.copy() for s in specs]
    children = {}
    for i, s in enumerate(specs):
        if s[1] >= 0:
            children.setdefault(s[1], []).append(i)
    desc = [0] * n
    for i in reversed(range(n)):
        if specs[i][1] >= 0:
            desc[specs[i][1]] += desc[i] + 1
    names = []
    with edit_mode(arm_obj) as ebs:
        made = []
        for i, (name, parent, frame, src_name) in enumerate(specs):
            eb = ebs.new(name)
            c = main_child(i, children, pos, desc)
            off = aim_offset(frame, pos[c] if c is not None else None)
            length = (pos[c] - pos[i]).length if c is not None else 0.0
            if length < MIN_LEN:
                length = max(LEAF_LEN if parent < 0 else made[parent][1] * 0.5, MIN_LEN)
            eb.length = length
            eb.matrix = bone_matrix(frame, off)
            eb.length = length
            if parent >= 0:
                eb.parent = made[parent][0]
            eb.use_connect = False
            eb[PROP_NAME] = src_name
            set_offset(eb, off)
            made.append((eb, length))
            names.append(eb.name)
    return names


def set_edit_frame(eb, frame: Matrix):
    """Move an EditBone so its frame becomes ``frame`` (keeps its offset and length)."""
    length = eb.length
    eb.matrix = bone_matrix(frame, offset_of(eb))
    eb.length = length


def parent_first(bones):
    """Bones (of one armature) sorted parents first, keeping the armature order otherwise."""
    order = {b.name: i for i, b in enumerate(bones)}
    out, seen = [], set()

    def visit(b):
        if b.name in seen:
            return
        if b.parent is not None:
            visit(b.parent)
        seen.add(b.name)
        out.append(b)

    for b in sorted(bones, key=lambda x: order[x.name]):
        visit(b)
    return out
