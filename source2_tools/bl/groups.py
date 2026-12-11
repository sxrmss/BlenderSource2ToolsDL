"""Groups: the hero, the custom model, the fit skeleton and the swap result each live in their own collection.

A group collection carries ``s2_kind`` ("hero", "custom", "fit", "swap") plus the hero info strings
(``s2_hero_codename``, ``s2_workspace``, ``s2_vmdl``, ``s2_hero_dir``).  It holds at most one armature and any
number of meshes.
"""
from __future__ import annotations

import bpy

KIND = "s2_kind"
ATTR_CODE, ATTR_WS, ATTR_VMDL, ATTR_DIR = "s2_hero_codename", "s2_workspace", "s2_vmdl", "s2_hero_dir"
HERO_ATTRS = (ATTR_CODE, ATTR_WS, ATTR_VMDL, ATTR_DIR)
KINDS = ("hero", "custom", "fit", "swap")


def new_group(name, kind, parent=None, replace=False):
    """A fresh collection called ``name`` (``replace`` deletes an existing one and everything in it)."""
    old = bpy.data.collections.get(name)
    if old is not None and replace:
        delete_group(old)
    col = bpy.data.collections.new(name)
    col[KIND] = kind
    (parent or bpy.context.scene.collection).children.link(col)
    return col


def delete_group(col):
    for o in list(col.all_objects):
        data = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Armature):
                bpy.data.armatures.remove(data)
    for c in list(col.children):
        delete_group(c)
    bpy.data.collections.remove(col)


def link(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def get_str(idb, key, default=""):
    v = idb.get(key) if idb is not None else None
    return str(v) if v is not None else default


def set_str(idb, key, value):
    idb[key] = str(value)


def kind_of(col):
    return col.get(KIND, "") if col is not None else ""


PROP_SHOWN = "s2_shown"         # on a mesh: "group|choice|choice": the hero's parts it only shows with


def find_group(kind, codename=None):
    """Newest collection of ``kind`` (optionally for hero ``codename``), or None."""
    found = [c for c in bpy.data.collections if c.get(KIND) == kind and
             (codename is None or c.get(ATTR_CODE) == codename)]
    return found[-1] if found else None


def group_of(obj):
    """The group collection an object belongs to (walks up from its collections), or None."""
    for c in obj.users_collection:
        if c.get(KIND):
            return c
    for c in bpy.data.collections:
        if c.get(KIND) and obj.name in c.all_objects:
            return c
    return None


def armature_of(col):
    arms = [o for o in col.all_objects if o.type == "ARMATURE"]
    return arms[0] if arms else None


def meshes_of(col):
    return [o for o in col.all_objects if o.type == "MESH"]


def mesh_armature(obj):
    """The armature deforming a mesh (its Armature modifier, else its parent), or None."""
    for md in obj.modifiers:
        if md.type == "ARMATURE" and md.object is not None:
            return md.object
    p = obj.parent
    return p if p is not None and p.type == "ARMATURE" else None


def copy_hero_info(src, dst):
    for a in HERO_ATTRS:
        if src.get(a):
            dst[a] = src[a]


def hero_info(col):
    return {a: get_str(col, a) for a in HERO_ATTRS}
