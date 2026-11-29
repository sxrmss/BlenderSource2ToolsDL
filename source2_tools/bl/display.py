"""Viewport display helpers: hide/show the non-deforming helper bones.

Hero skeletons carry helper bones (weapon targets, props, IK targets, attach / aim helpers, unskinned twist bones)
that never skin a vertex; many sit at the origin.  ``classify_helper_joints`` finds them and ``set_helper_bones``
puts them in the armature bone collection "Helpers" whose visibility it switches.  Display only: the bones stay
where they are, so export and animation are unaffected.
"""
from __future__ import annotations

import re

import bpy

from . import groups, rig

HELPER_RE = re.compile(r"(weapon|prop|(^|[_.\s])ik($|[_.\s\d])|ik_|_ik|aim|attach|target|helper|pole|twist|"
                       r"socket|hardpoint|muzzle|ctrl|offset|dummy|locator|fx_|_fx|camera)", re.IGNORECASE)
ORIGIN_RADIUS = 0.02      # metres: "positioned at the origin"
LONG_BONE = 0.2           # metres: a parent -> child line this long from the origin looks like clutter
COLLECTION = "Helpers"
__all__ = ["classify_helper_joints", "skinned_bones", "set_helper_bones", "toggle_helper_bones", "helper_state",
           "helper_collection"]


def skinned_bones(arm):
    """Names of the bones of ``arm`` that carry a non-zero weight in a mesh it deforms."""
    out = set()
    bones = arm.data.bones
    for o in bpy.data.objects:
        if o.type != "MESH" or groups.mesh_armature(o) != arm:
            continue
        names = {g.index: g.name for g in o.vertex_groups if g.name in bones}
        if not names:
            continue
        for v in o.data.vertices:
            for g in v.groups:
                if g.weight > 0.0 and g.group in names:
                    out.add(names[g.group])
    return out


def classify_helper_joints(arm):
    """Bone names of ``arm`` that are helpers: they (and their descendants) never skin a vertex and they are
    named like a helper, or sit at the origin with a long line to a far-away parent."""
    skinned = skinned_bones(arm)
    deforming = set()
    for n in skinned:
        b = arm.data.bones[n]
        while b is not None:
            deforming.add(b.name)
            b = b.parent
    out = []
    for b in rig.parent_first(list(arm.data.bones)):
        if b.name in deforming:
            continue
        named = bool(HELPER_RE.search(rig.s2_name(b)))
        far = False
        if b.parent is not None:
            p = rig.frame_of(b).translation
            far = p.length < ORIGIN_RADIUS and (p - rig.frame_of(b.parent).translation).length > LONG_BONE
        if named or far:
            out.append(b.name)
    return out


def helper_collection(arm, create=True):
    coll = arm.data.collections.get(COLLECTION)
    if coll is None and create:
        coll = arm.data.collections.new(COLLECTION)
    return coll


def helper_state(arm):
    """True when the helper bones are currently hidden."""
    coll = helper_collection(arm, create=False)
    return bool(coll is not None and len(coll.bones) and not coll.is_visible)


def set_helper_bones(arm, visible, helpers=None):
    """Put the helpers (default: :func:`classify_helper_joints`) in the "Helpers" bone collection and show / hide
    it.  Returns the number of helper bones."""
    if helpers is None:
        helpers = classify_helper_joints(arm)
    coll = helper_collection(arm)
    for n in helpers:
        b = arm.data.bones.get(n)
        if b is not None:
            coll.assign(b)
            b.hide = not visible           # also hides bones that sit in another visible collection
    for b in coll.bones:
        b.hide = not visible
    coll.is_visible = bool(visible)
    return len(helpers)


def toggle_helper_bones(arm):
    """Hide the helper bones, or show them again when they are hidden.  Returns dict(count, hidden, names)."""
    helpers = classify_helper_joints(arm)
    coll = helper_collection(arm, create=False)
    if coll is not None:
        helpers = list(dict.fromkeys(helpers + [b.name for b in coll.bones]))
    if not helpers:
        return {"count": 0, "hidden": False, "names": []}
    hide = not helper_state(arm)
    set_helper_bones(arm, not hide, helpers)
    return {"count": len(helpers), "hidden": hide, "names": [rig.s2_name(arm.data.bones[n]) for n in helpers]}
