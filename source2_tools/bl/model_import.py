"""Load models Blender itself can read (.fbx, .obj, .glb/.gltf, .blend) into the add-on's scene format.

The file is loaded into a temporary collection, fixed up, converted with the exporter in world space (so it goes
through exactly the same fitting / import path as .mdl / .smd / .dmx models), then everything it created is
removed again:

* textures whose path points to another computer (common in downloaded FBX files) are relinked by file name
  from the folders next to the model;
* meshes without a skin (props like a staff or a hat) are bound rigidly to the nearest bone of the model's
  skeleton (or to the bone they are parented to), so they follow it;
* object and material suffixes are cleaned while numbered bone chains keep their original names.
"""
from __future__ import annotations

import os
import re

import bpy
from mathutils import Vector

from ..core import bonemap_guess
from ..core import scene as S
from . import exporter, groups, importer

BLENDER_EXTS = (".fbx", ".obj", ".glb", ".gltf", ".blend")
_IMAGE_EXTS = (".png", ".tga", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".psd", ".dds", ".exr")
_SUFFIX = re.compile(r"\.\d{3}$")
_DATA = ("objects", "meshes", "armatures", "materials", "images", "actions", "node_groups", "collections",
         "textures", "cameras", "lights", "curves")


def _say(log, text):
    if log:
        log(text)


def strip_suffix(name):
    return _SUFFIX.sub("", name or "")


# --------------------------------------------------------------------------- textures
def _search_dirs(model_path):
    d = os.path.dirname(os.path.abspath(model_path))
    up = os.path.dirname(d)
    out = [d, os.path.join(d, "textures"), os.path.join(d, "Textures"), up, os.path.join(up, "textures"),
           os.path.join(up, "Textures")]
    return [p for p in out if os.path.isdir(p)]


def find_image(name, model_path):
    """Find ``name`` (a file name) near the model: its folder, ./textures, ../textures, then a shallow walk."""
    low = name.lower()
    stem = os.path.splitext(low)[0]
    nearby = set()
    for d in _search_dirs(model_path):
        for f in os.listdir(d):
            if f.lower() == low:
                return os.path.join(d, f)
            base, ext = os.path.splitext(f.lower())
            if base == low and ext in _IMAGE_EXTS and os.path.isfile(os.path.join(d, f)):
                nearby.add(os.path.normcase(os.path.join(d, f)))
    if nearby:
        return nearby.pop() if len(nearby) == 1 else ""
    root = os.path.dirname(os.path.dirname(os.path.abspath(model_path)))
    hits = []
    for dirpath, dirs, files in os.walk(root):
        if dirpath[len(root):].count(os.sep) >= 3:
            dirs[:] = []
        for f in files:
            fl = f.lower()
            if fl == low:
                return os.path.join(dirpath, f)
            if os.path.splitext(fl)[0] in (stem, low) and fl.endswith(_IMAGE_EXTS):
                hits.append(os.path.join(dirpath, f))
    converted = [p for p in hits if os.path.splitext(os.path.basename(p).lower())[0] == low]
    candidates = converted or hits
    return candidates[0] if len(candidates) == 1 else ""


def _sidecar_color(material, model_path):
    """Use an unambiguous, material-named albedo when a file has no color image."""
    prefix = material.casefold()
    stems = {prefix + suffix for suffix in ("_base_color", "_basecolor", "_albedo", "_diffuse")}
    hits = set()
    for folder in set(_search_dirs(model_path)):
        for entry in os.scandir(folder):
            stem, ext = os.path.splitext(entry.name.casefold())
            if stem in stems and ext in _IMAGE_EXTS and entry.is_file():
                hits.add(os.path.normcase(entry.path))
    return hits.pop() if len(hits) == 1 else ""


def image_path(img):
    """Absolute file path of an image datablock ('' when packed-only / generated)."""
    if img is None or img.source not in {"FILE", "SEQUENCE", "TILED"}:
        return ""
    return os.path.abspath(bpy.path.abspath(img.filepath, library=img.library)) if img.filepath else ""


def _unpack(img, folder):
    """Write a packed image (glb, packed .blend) next to the cache so the build can read it."""
    if not img.packed_file:
        return ""
    os.makedirs(folder, exist_ok=True)
    ext = "." + (img.file_format or "PNG").lower().replace("jpeg", "jpg")
    out = os.path.join(folder, bpy.path.clean_name(strip_suffix(img.name)) + (ext if ext != ".targa" else ".tga"))
    try:
        with open(out, "wb") as f:
            f.write(img.packed_file.data)
        return out
    except OSError:
        return ""


def relink_images(images, model_path, log=None):
    """Point images whose file is missing at a same-named image next to the model.  Returns how many were fixed."""
    fixed = 0
    for img in images:
        p = image_path(img)
        if not p or os.path.isfile(p) or img.packed_file:
            continue
        hit = find_image(os.path.basename(p.replace("\\", "/")), model_path)
        if hit:
            img.filepath = hit
            _say(log, "texture relinked: %s -> %s" % (os.path.basename(p), hit))
            fixed += 1
        else:
            _say(log, "WARNING: texture not found: %s" % p)
    return fixed


def _upstream_image(socket, seen=None):
    """First Image Texture node feeding ``socket`` (through mix / colour nodes)."""
    seen = seen or set()
    for link in socket.links:
        n = link.from_node
        if n.name in seen:
            continue
        seen.add(n.name)
        if n.bl_idname == "ShaderNodeTexImage" and n.image is not None:
            return n.image
        for s in n.inputs:
            img = _upstream_image(s, seen)
            if img is not None:
                return img
    return None


def material_textures(mat):
    """{"color": path, "normal": path} read from a node material's Principled BSDF."""
    out = {}
    if mat is None or mat.node_tree is None:
        return out
    bsdf = next((n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if bsdf is None:
        return out
    img = _upstream_image(bsdf.inputs["Base Color"])
    if img is not None:
        out["color"] = img
    nrm = bsdf.inputs["Normal"]
    for link in nrm.links:
        n = link.from_node
        if n.bl_idname == "ShaderNodeNormalMap":
            img = _upstream_image(n.inputs["Color"])
            if img is not None:
                out["normal"] = img
    return out


# --------------------------------------------------------------------------- loading
def _snapshot():
    return {k: set(getattr(bpy.data, k)) for k in _DATA}


def _remove_new(before):
    for k in reversed(_DATA):
        coll = getattr(bpy.data, k)
        for idb in list(set(coll) - before[k]):
            try:
                coll.remove(idb)
            except (ReferenceError, RuntimeError):
                pass


def _load_file(path, col, existing=(), anim=False):
    """Load ``path`` into collection ``col`` (made the active collection while importing).  ``existing``: the
    objects that were in the scene before, left alone.  ``anim``: also the animations of an FBX."""
    ext = os.path.splitext(path)[1].lower()
    vl = bpy.context.view_layer
    prev = vl.active_layer_collection
    lc = next((c for c in vl.layer_collection.children if c.collection == col), None)
    if lc is not None:
        vl.active_layer_collection = lc
    try:
        if ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=path, use_anim=anim)
        elif ext == ".obj":
            bpy.ops.wm.obj_import(filepath=path)
        elif ext in (".glb", ".gltf"):
            bpy.ops.import_scene.gltf(filepath=path)
        elif ext == ".blend":
            with bpy.data.libraries.load(path, link=False) as (src, dst):
                dst.objects = list(src.objects)
            for o in dst.objects:
                if o is not None:
                    col.objects.link(o)
        else:
            raise ValueError("not a Blender-readable model: %s" % path)
    finally:
        vl.active_layer_collection = prev
    for o in list(bpy.context.scene.collection.all_objects):     # some importers ignore the active collection
        if o.name not in col.all_objects and o not in existing:
            groups.link(o, col)


def rigid_bind_props(meshes, arm, log=None):
    """Give unskinned meshes a single vertex group: the bone they are parented to, else the nearest bone."""
    if arm is None:
        return {}
    heads = [(b.name, arm.matrix_world @ b.head_local) for b in arm.data.bones]
    bone_names = {n for n, _p in heads}
    out = {}
    for m in meshes:
        if any(g.name in bone_names for g in m.vertex_groups) and groups.mesh_armature(m) is arm:
            continue
        if m.parent is arm and m.parent_type == "BONE" and m.parent_bone in bone_names:
            best = m.parent_bone
        else:
            corners = [m.matrix_world @ Vector(c) for c in m.bound_box]
            c = sum(corners, Vector()) / 8.0
            best = min(heads, key=lambda h: (h[1] - c).length)[0]
        mw = m.matrix_world.copy()
        importer.set_weights(m, [[(best, 1.0)]] * len(m.data.vertices))
        m.parent = None
        m.matrix_world = mw
        importer.bind(m, arm)
        out[m.name] = best
        _say(log, "%s has no skin: attached to bone %s" % (strip_suffix(m.name), bonemap_guess.clean_name(best)))
    return out


def load_scene(path, log=None, tex_cache=None) -> S.Scene:
    """Read ``path`` with Blender's own importer and return a :class:`scene.Scene` (Source space)."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in BLENDER_EXTS:
        raise ValueError("not a Blender-readable model: %s" % path)
    before = _snapshot()
    existing = set(bpy.context.scene.collection.all_objects)
    col = bpy.data.collections.new("s2import")
    bpy.context.scene.collection.children.link(col)
    try:
        _load_file(path, col, existing)
        new_images = [i for i in bpy.data.images if i not in before["images"]]
        relink_images(new_images, path, log)
        arms = [o for o in col.all_objects if o.type == "ARMATURE"]
        # the glTF importer adds a mesh (an "Icosphere") to draw bones with: not part of the model
        shapes = {pb.custom_shape for a in arms for pb in a.pose.bones if pb.custom_shape is not None}
        meshes = [o for o in col.all_objects if o.type == "MESH" and len(o.data.polygons) and o not in shapes]
        if not meshes:
            raise ValueError("%s contains no meshes" % os.path.basename(path))
        arm = None
        if arms:
            used = {}
            for m in meshes:
                a = groups.mesh_armature(m)
                if a in arms:
                    used[a] = used.get(a, 0) + 1
            arm = max(arms, key=lambda a: (used.get(a, 0), len(a.data.bones)))
            for o in [o for o in col.all_objects if o.type == "ARMATURE"]:
                o.data.pose_position = "REST"
            rigid_bind_props(meshes, arm, log)
            for m in meshes:          # meshes deformed by another armature count as loose props of this one
                other = groups.mesh_armature(m)
                if other is not None and other is not arm:
                    for md in [x for x in m.modifiers if x.type == "ARMATURE"]:
                        m.modifiers.remove(md)
                    m.vertex_groups.clear()
            rigid_bind_props(meshes, arm, log)
        scene = exporter.export_scene(meshes, arm, {"world": True})
        mats = {}
        for m in meshes:
            for slot in m.material_slots:
                if slot.material is not None:
                    mats[exporter.material_info(slot.material)[0]] = slot.material
        unpack_dir = tex_cache or os.path.join(os.path.dirname(os.path.abspath(path)), "_s2_textures")
        taken = set()
        for mat in scene.materials:
            bm = mats.get(mat.name)
            base = strip_suffix(mat.name)
            name, k = base, 1
            while name in taken:
                k += 1
                name = "%s_%d" % (base, k)
            taken.add(name)
            mat.name = name
            mat.path = strip_suffix(mat.path) if mat.path else ""
            for role, img in material_textures(bm).items():
                p = image_path(img)
                if not (p and os.path.isfile(p)):
                    p = _unpack(img, unpack_dir)
                if p and os.path.isfile(p):
                    mat.textures[role] = p
            if "color" not in mat.textures:
                sidecar = _sidecar_color(base, path)
                if sidecar:
                    mat.textures["color"] = sidecar
                    _say(log, "%s: linked color texture %s" % (name, sidecar))
        for b in scene.skeleton.bones:
            b.name = bonemap_guess.clean_name(b.name)
        for m in scene.meshes:
            m.name = strip_suffix(m.name)
        for w in getattr(scene, "warnings", []) or []:
            _say(log, w)
        scene.source_path = path
        return scene
    finally:
        _remove_new(before)          # includes the temporary collection
