"""Textures & UVs: material table data, texture assignment, hero reference textures, UV tools and checks.

Plain functions (no UI) so everything runs in background Blender; the panel is the front end.

Faces are addressed as ``{object name: [polygon indices]}`` everywhere (``MaterialRow.faces``, ``CheckItem.items``,
``selected_faces()``).  Shader settings the Deadlock build reads are custom properties on the Material (see
``materials_export.get_s2_settings`` / ``set_s2_setting``).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

import bmesh
import bpy

from ..core.pipeline import texcheck
from ..core.pipeline.materials import sanitize_name
from . import groups, importer, materials_export as mx

__all__ = ["resolve_meshes", "list_materials", "set_color_texture", "set_normal_texture", "clear_normal_texture",
           "reload_texture", "assign_new_material", "rename_material", "select_material_faces", "load_hero_textures",
           "hero_texture_dir", "hero_texture_files", "open_folder", "open_uv_editor", "uv_snapshot", "checker_on",
           "checker_off", "checker_active", "check_uvs", "check_textures", "select_items", "convert_to_png",
           "selected_faces", "CheckItem", "MaterialRow"]

PROP_HERO_TEX = "s2_hero_texture"
PROP_HERO_VMAT = "s2_hero_vmat"
PROP_HERO_TEX_ROOT = "s2_hero_texture_root"
PROP_CHECKER_NODE = "s2_checker_node"       # on a material: name of its temporary checker node
PROP_CHECKER_COLOR = "s2_checker_color"     # on a material: its constant colour before the checker
CHECKER_IMAGE = "s2_uv_checker"


# --------------------------------------------------------------------------- scope
def _mesh_objects(objs):
    out = []
    for o in objs:
        if o is not None and o.type == "MESH" and o not in out:
            out.append(o)
    return out


def _obj(name_or_obj):
    return bpy.data.objects.get(name_or_obj) if isinstance(name_or_obj, str) else name_or_obj


def resolve_meshes(scope="auto"):
    """Mesh objects the tools work on.  ``scope``: ``auto`` (selection, else swap/custom group, else all non-hero
    meshes), ``selection``, ``swap``, ``custom``, ``hero`` or ``scene``."""
    def group(kind):
        g = groups.find_group(kind)
        return _mesh_objects(groups.meshes_of(g)) if g is not None else []

    if scope in ("auto", "selection"):
        try:
            sel = list(bpy.context.selected_objects)
        except AttributeError:
            sel = [o for o in bpy.data.objects if o.select_get()]
        r = _mesh_objects(sel)
        if r or scope == "selection":
            return r
    if scope in ("auto", "swap"):
        r = group("swap")
        if r or scope == "swap":
            return r
    if scope in ("auto", "custom"):
        r = group("custom")
        if r or scope == "custom":
            return r
    if scope == "hero":
        return group("hero")
    everything = _mesh_objects(bpy.context.scene.objects)
    if scope == "scene":
        return everything
    heroes = set(o.name for o in group("hero"))
    return [m for m in everything if m.name not in heroes]


def _sync_edit(obj):
    """Make ``obj.data`` reflect edit-mode changes (no-op in object mode)."""
    if obj.mode == "EDIT":
        obj.update_from_editmode()


# --------------------------------------------------------------------------- material table
class MaterialRow(object):
    """One material used by the scope: everything the table / detail panel shows."""

    def __init__(self, material, faces):
        self.material = material
        self.faces = faces                                  # {object name: [polygon ids]}
        self.face_count = sum(len(v) for v in faces.values())
        self.color_node = mx.color_image_node(material)
        self.color_path = mx.raw_file_path(self.color_node) if self.color_node else ""
        self.normal_node, _nm = mx.normal_image_node(material)
        self.normal_path = mx.raw_file_path(self.normal_node) if self.normal_node else ""
        self.settings = mx.get_s2_settings(material)
        self.display_name = mx.shader_material_name(material)
        self.engine_name = sanitize_name(self.display_name)

    @property
    def shader(self):
        return self.material

    @property
    def meshes(self):
        return [bpy.data.objects[n] for n in self.faces if n in bpy.data.objects]

    def __repr__(self):
        return "MaterialRow(%s, %d faces)" % (self.material.name, self.face_count)


def _face_materials(obj):
    me = obj.data
    idx = [0] * len(me.polygons)
    if idx:
        me.polygons.foreach_get("material_index", idx)
    return idx


def list_materials(meshes):
    """``[MaterialRow]`` for every material used by ``meshes`` (sorted by name)."""
    by = {}
    for obj in _mesh_objects(meshes):
        _sync_edit(obj)
        slots = obj.material_slots
        for fi, mi in enumerate(_face_materials(obj)):
            if 0 <= mi < len(slots) and slots[mi].material is not None:
                m = slots[mi].material
                by.setdefault(m.name, (m, {}))[1].setdefault(obj.name, []).append(fi)
    return [MaterialRow(by[k][0], by[k][1]) for k in sorted(by)]


# --------------------------------------------------------------------------- texture assignment
def _principled(mat):
    sh = mx.surface_shader(mat)
    if sh is not None:
        return sh
    nt = mat.node_tree
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (300, 0)
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return bsdf


def _load_image(path, non_color=False):
    path = os.path.normpath(path) if path else path
    img = bpy.data.images.load(path, check_existing=True)
    if non_color:
        try:
            img.colorspace_settings.name = "Non-Color"
        except TypeError:
            pass
    return img


def _image_for(path, non_color=False):
    """An Image for ``path`` (a placeholder Image pointing at the path when the file does not exist yet)."""
    if path and os.path.isfile(path):
        return _load_image(path, non_color)
    img = bpy.data.images.new(os.path.basename(path or "missing") or "missing", 4, 4)
    img.source = "FILE"
    img.filepath = path or ""
    return img


def set_color_texture(mat, path):
    """Point the material's colour at ``path`` (creates the Image Texture node when there is none).
    Returns the node."""
    checker_off([mat])
    node = mx.color_image_node(mat)
    if node is not None:
        node.image = _image_for(path)
    else:
        bsdf = _principled(mat)
        node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        node.name = node.label = "s2_color"
        node.location = (bsdf.location.x - 420, bsdf.location.y + 260)
        node.image = _image_for(path)
        sock = mx._input(bsdf, mx.COLOR_INPUTS)
        if sock is None:
            raise RuntimeError("%s has no colour input" % mat.name)
        mat.node_tree.links.new(node.outputs["Color"], sock)
    return node


def set_normal_texture(mat, path):
    """Tangent-space normal map (Image Texture -> Normal Map -> shader Normal).  Returns the image node."""
    node, _nm = mx.normal_image_node(mat)
    if node is not None:
        node.image = _image_for(path, non_color=True)
        return node
    bsdf = _principled(mat)
    nt = mat.node_tree
    node = nt.nodes.new("ShaderNodeTexImage")
    node.name = node.label = "s2_normal"
    node.location = (bsdf.location.x - 620, bsdf.location.y - 200)
    node.image = _image_for(path, non_color=True)
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.location = (bsdf.location.x - 300, bsdf.location.y - 200)
    nt.links.new(node.outputs["Color"], nm.inputs["Color"])
    sock = mx._input(bsdf, mx.NORMAL_INPUTS)
    if sock is None:
        raise RuntimeError("%s has no normal input" % mat.name)
    nt.links.new(nm.outputs["Normal"], sock)
    return node


def clear_normal_texture(mat):
    """Disconnect the normal map (the Normal Map / Bump + image nodes are removed)."""
    sh = mx.surface_shader(mat)
    if sh is None:
        return 0
    sock = mx._input(sh, mx.NORMAL_INPUTS)
    up = mx._upstream(sock)
    doomed = []
    if up is not None:
        doomed.append(up)
        if up.bl_idname in ("ShaderNodeNormalMap", "ShaderNodeBump"):
            for s in up.inputs:
                u = mx._upstream(s)
                if u is not None and u.bl_idname == "ShaderNodeTexImage":
                    doomed.append(u)
    nt = mat.node_tree
    n = 0
    for node in doomed:
        if node.bl_idname in ("ShaderNodeNormalMap", "ShaderNodeBump", "ShaderNodeTexImage"):
            nt.nodes.remove(node)
            n += 1
    return n


def reload_texture(mat):
    """Re-read the material's colour (and normal) image from disk.  Returns the number reloaded."""
    n = 0
    for node in (mx.color_image_node(mat), mx.normal_image_node(mat)[0]):
        if node is not None and node.image is not None:
            try:
                node.image.reload()
                n += 1
            except Exception:  # noqa: BLE001
                pass
    return n


def convert_to_png(path, out_dir=None):
    """Convert any image Blender can read to PNG next to ``path`` (or in ``out_dir``).  Returns the new path."""
    return mx.to_png(path, out_dir)


# --------------------------------------------------------------------------- faces / materials
def selected_faces():
    """``{object name: [polygon ids]}`` of the selected faces: in edit mode the selected polygons, in object mode
    every face of the selected mesh objects."""
    out = {}
    try:
        sel = list(bpy.context.selected_objects)
    except AttributeError:
        sel = [o for o in bpy.data.objects if o.select_get()]
    edit = getattr(bpy.context, "edit_object", None)
    if edit is not None and edit not in sel:
        sel.append(edit)
    for obj in _mesh_objects(sel):
        if obj.mode == "EDIT":
            obj.update_from_editmode()
            ids = [p.index for p in obj.data.polygons if p.select]
        else:
            ids = list(range(len(obj.data.polygons)))
        if ids:
            out[obj.name] = ids
    return out


def _set_face_slot(obj, ids, slot):
    ids = set(ids)
    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(obj.data)
        for f in bm.faces:
            if f.index in ids:
                f.material_index = slot
        bmesh.update_edit_mesh(obj.data)
        return
    me = obj.data
    idx = _face_materials(obj)
    for i in ids:
        if 0 <= i < len(idx):
            idx[i] = slot
    me.polygons.foreach_set("material_index", idx)
    me.update()


def _slot_of(obj, mat):
    for i, s in enumerate(obj.material_slots):
        if s.material == mat:
            return i
    obj.data.materials.append(mat)
    return len(obj.material_slots) - 1


def _node_name(name):
    base = re.sub(r"[^0-9A-Za-z_]", "_", (name or "").strip()) or "material"
    return "m_" + base if base[0].isdigit() else base


def assign_new_material(name, faces=None, color_path=None):
    """New Principled material named ``name`` (made unique) on ``faces`` (``{object name: [ids]}``, default: the
    selected faces).  ``s2_material_name`` records the artist's name; the engine name is its sanitized form."""
    faces = faces if faces is not None else selected_faces()
    if not faces:
        raise RuntimeError("Select some faces (or an object) first.")
    mat = bpy.data.materials.new(_node_name(name))
    _principled(mat)
    mat[importer.MAT_NAME] = (name or "").strip() or mat.name
    for oname, ids in faces.items():
        obj = _obj(oname)
        if obj is None or obj.type != "MESH":
            continue
        if obj.mode != "EDIT" and not obj.material_slots:
            obj.data.materials.append(None)          # keep the other faces' material (none) in slot 0
        _set_face_slot(obj, ids, _slot_of(obj, mat))
    if color_path:
        set_color_texture(mat, color_path)
    return mat


def rename_material(mat, new_name):
    """Rename a material; ``s2_material_name`` (used for the engine .vmat name) follows.
    Returns ``(new material name, engine name)``."""
    new_name = (new_name or "").strip()
    if not new_name:
        raise ValueError("Empty material name")
    mat.name = _node_name(new_name)
    mat[importer.MAT_NAME] = new_name
    return mat.name, sanitize_name(new_name)


def _select_faces(faces, add=False):
    """Select polygons ``{object name: [ids]}`` (edit mode aware).  Returns the number selected."""
    n = 0
    for oname, ids in faces.items():
        obj = _obj(oname)
        if obj is None or obj.type != "MESH":
            continue
        ids = set(i for i in ids if 0 <= i < len(obj.data.polygons))
        if obj.mode == "EDIT":
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            if not add:
                for f in bm.faces:
                    f.select_set(False)
            for i in ids:
                bm.faces[i].select_set(True)
            bm.select_flush_mode()
            bmesh.update_edit_mesh(obj.data)
        else:
            me = obj.data
            if not add:
                me.polygons.foreach_set("select", [False] * len(me.polygons))
                me.edges.foreach_set("select", [False] * len(me.edges))
                me.vertices.foreach_set("select", [False] * len(me.vertices))
            for i in ids:
                p = me.polygons[i]
                p.select = True
                for v in p.vertices:
                    me.vertices[v].select = True
            for e in me.edges:
                if me.vertices[e.vertices[0]].select and me.vertices[e.vertices[1]].select:
                    e.select = True
            me.update()
        try:
            obj.select_set(True)
        except RuntimeError:
            pass
        n += len(ids)
    return n


def select_material_faces(rows, add=False):
    """Select the faces that use the material(s) of ``rows`` (``MaterialRow``s).  Returns the face count."""
    faces = {}
    for r in rows:
        for o, ids in r.faces.items():
            faces.setdefault(o, []).extend(ids)
    return _select_faces(faces, add=add)


# --------------------------------------------------------------------------- hero textures
def open_folder(path):
    """Show ``path`` (folder, or the folder of a file) in the OS file browser."""
    if not path:
        return False
    p = os.path.normpath(path)
    if os.path.isfile(p):
        p = os.path.dirname(p)
    if not os.path.isdir(p):
        return False
    if os.name == "nt":
        os.startfile(p)  # noqa: S606
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", p])
    return True


def _short_code(c):
    c = (c or "").strip()
    return c[5:] if c.lower().startswith("hero_") else c


def _default_workspace():
    from ..core.pipeline import paths
    ws = paths.Settings().get("workspace")
    return ws or os.path.join(os.path.dirname(paths.default_settings_path()), "workspace")


def _hero_group_info(hero):
    """``(codename, workspace, hero_dir, model_dir_rel, collection or None)`` from a hero collection or a codename."""
    col = hero if isinstance(hero, bpy.types.Collection) else None
    if col is None and isinstance(hero, str) and hero in bpy.data.collections:
        col = bpy.data.collections[hero]
    if col is not None and groups.get_str(col, groups.ATTR_CODE):
        info = groups.hero_info(col)
        code = _short_code(info[groups.ATTR_CODE])
        ws = info[groups.ATTR_WS] or _default_workspace()
        hd = info[groups.ATTR_DIR] or os.path.join(ws, code, "decompiled")
        vm = info[groups.ATTR_VMDL]
        rel = ""
        if vm and hd and os.path.isabs(vm):
            try:
                rel = os.path.relpath(vm, hd).replace("\\", "/")
            except ValueError:
                rel = ""
        elif vm:
            rel = vm.replace("\\", "/")
        rel = rel.rsplit("/", 1)[0] if "/" in rel else "models/heroes_wip/%s" % code
        return code, ws, hd, rel, col
    code = _short_code(hero if isinstance(hero, str) else "")
    if not code:
        raise RuntimeError("No hero selected.")
    for kind in ("hero", "swap", "fit"):
        for cand in (code, "hero_" + code):
            g = groups.find_group(kind, cand)
            if g is not None:
                return _hero_group_info(g)
    ws = _default_workspace()
    return code, ws, os.path.join(ws, code, "decompiled"), "models/heroes_wip/%s" % code, None


def hero_texture_dir(hero):
    """Folder holding the hero's decompiled materials + PNG textures (may not exist yet)."""
    code, ws, _hd, _rel, _g = _hero_group_info(hero)
    return os.path.join(ws, code, "hero_materials")


def hero_texture_files(hero):
    """``[(material stem, colour png path)]`` already extracted for ``hero``."""
    from ..core.pipeline import decompile
    out = []
    root = hero_texture_dir(hero)
    for dp, _dn, fns in os.walk(root):
        for fn in sorted(fns):
            if fn.endswith(".vmat"):
                tex = decompile.read_vmat_textures(os.path.join(dp, fn))
                col = tex.get("TextureColor1", "")
                png = os.path.join(root, *col.split("/"))
                if col.lower().endswith(".png") and os.path.isfile(png):
                    out.append((fn[:-5], png))
    return out


def _vmat_key(p):
    p = (p or "").replace("\\", "/").lower()
    for e in (".vmat_c", ".vmat"):
        if p.endswith(e):
            p = p[:-len(e)]
    return p.lstrip("/")


def _const_rgb(text):
    m = re.match(r"\s*\[\s*([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)", text or "")
    return tuple(float(x) for x in m.groups()) if m else ()


def load_hero_textures(hero, deadlock_root=None, normals=False, force=False, log=None, materials=None):
    """Give the imported hero meshes their real textures in the viewport.

    ``hero`` = hero collection (``necro_hero``) or codename.  Hero materials are decompiled once
    (``decompile.decompile_materials`` -> ``<workspace>/<code>/hero_materials``) and every material whose
    ``s2_material_path`` / ``s2_material_name`` matches a hero vmat gets its ``TextureColor1`` PNG (constant colours
    become the base colour).  Returns dict(folder, assigned=[(material, png)], missing=[material], vmats=n).
    """
    from ..core.pipeline import decompile, paths
    say = log or (lambda _m: None)
    code, _ws, _hd, rel, col = _hero_group_info(hero)
    out_dir = hero_texture_dir(hero)
    vmats = []
    if os.path.isdir(out_dir) and not force:
        for dp, _dn, fns in os.walk(out_dir):
            vmats += [os.path.join(dp, f) for f in fns if f.endswith(".vmat")]
    if not vmats:
        dl = deadlock_root or paths.Settings().deadlock_root()
        if not dl:
            raise RuntimeError("Deadlock folder not found (Setup): cannot extract the hero's textures.")
        say("decompiling %s materials (Source2Viewer) ..." % code)
        vmats = decompile.decompile_materials(dl, [rel.rstrip("/") + "/materials/"], out_dir)
        if not vmats:
            raise RuntimeError("No materials found for %s under %s/materials/" % (code, rel))
    by_key, by_stem = {}, {}
    for v in vmats:
        rp = os.path.relpath(v, out_dir).replace("\\", "/")
        by_key[_vmat_key(rp)] = v
        by_stem[os.path.splitext(os.path.basename(v))[0].lower()] = v
    if materials is None:
        materials = list(mx.materials_of_meshes(groups.meshes_of(col) if col is not None else resolve_meshes("hero")))
    assigned, missing = [], []
    for m in materials:
        key = _vmat_key(str(m.get(importer.MAT_PATH) or ""))
        v = by_key.get(key) or by_stem.get(mx.shader_material_name(m).lower()) or \
            by_stem.get(key.rsplit("/", 1)[-1] if key else "")
        if not v:
            missing.append(m)
            continue
        tex = decompile.read_vmat_textures(v)
        m[PROP_HERO_VMAT] = v
        m[PROP_HERO_TEX_ROOT] = out_dir
        colp = tex.get("TextureColor1", "")
        png = os.path.join(out_dir, *colp.split("/")) if colp.lower().endswith((".png", ".tga")) else ""
        if png and os.path.isfile(png):
            set_color_texture(m, png)
            m[PROP_HERO_TEX] = png
            assigned.append((m, png))
        else:
            rgb = _const_rgb(colp) or _const_rgb(tex.get("TextureNprTramsissiveColor1", ""))
            if rgb:
                sock = mx._input(_principled(m), mx.COLOR_INPUTS)
                if sock is not None and not sock.is_linked:
                    sock.default_value = (rgb[0], rgb[1], rgb[2], 1.0)
            missing.append(m)
            continue
        nrm = tex.get("TextureNormal1", "")
        npng = os.path.join(out_dir, *nrm.split("/")) if nrm else ""
        if normals and nrm.lower().endswith(".png") and os.path.isfile(npng):
            set_normal_texture(m, npng)
    return {"folder": out_dir, "assigned": assigned, "missing": missing, "vmats": len(vmats)}


# --------------------------------------------------------------------------- viewport helpers: checker
def _checker_png():
    d = os.path.join(tempfile.gettempdir(), "source2_tools")
    p = os.path.join(d, "uv_checker_512.png")
    if not os.path.isfile(p):
        os.makedirs(d, exist_ok=True)
        texcheck.write_checker_png(p, 512, 16)
    return p


def _checker_image():
    img = bpy.data.images.get(CHECKER_IMAGE)
    if img is None:
        img = bpy.data.images.load(_checker_png(), check_existing=False)
        img.name = CHECKER_IMAGE
    return img


def _all_materials(mats):
    return list(mats) if mats is not None else list(bpy.data.materials)


def _temp_checker_of(mat):
    n = mat.get(PROP_CHECKER_NODE)
    if n and mat.node_tree is not None:
        return mat.node_tree.nodes.get(str(n))
    return None


def checker_active(materials=None):
    """True when any of ``materials`` (default: every material) currently shows the checker."""
    for m in _all_materials(materials):
        if m is None or m.node_tree is None:
            continue
        if _temp_checker_of(m) is not None:
            return True
        node = mx.color_image_node(m)
        if node is not None and node.get(mx.CHECKER_BACKUP) is not None:
            return True
    return False


def checker_on(materials):
    """Swap the colour textures of ``materials`` for a checker (restore exactly with :func:`checker_off`)."""
    n = 0
    for m in materials:
        if m is None or m.node_tree is None or _temp_checker_of(m) is not None:
            continue
        node = mx.color_image_node(m)
        if node is not None:
            if node.get(mx.CHECKER_BACKUP) is not None:
                continue
            img = node.image
            node[mx.CHECKER_BACKUP] = img.name if img is not None else ""
            node[mx.CHECKER_BACKUP_PATH] = mx._raw_image_path(img) if img is not None else ""
            if img is not None:
                img.use_fake_user = True        # keep the datablock alive while the checker is shown
            node.image = _checker_image()
            n += 1
        else:
            bsdf = _principled(m)
            sock = mx._input(bsdf, mx.COLOR_INPUTS)
            if sock is None:
                continue
            tmp = m.node_tree.nodes.new("ShaderNodeTexImage")
            tmp.name = tmp.label = "s2_checker"
            tmp[mx.CHECKER_TEMP] = 1
            tmp.image = _checker_image()
            tmp.location = (bsdf.location.x - 420, bsdf.location.y + 260)
            if not sock.is_linked and hasattr(sock, "default_value"):
                m[PROP_CHECKER_COLOR] = [float(c) for c in sock.default_value]
            m.node_tree.links.new(tmp.outputs["Color"], sock)
            m[PROP_CHECKER_NODE] = tmp.name
            n += 1
    return n


def checker_off(materials=None):
    """Put the original textures / constant colours back.  ``materials=None`` = every material."""
    n = 0
    for m in _all_materials(materials):
        if m is None or m.node_tree is None:
            continue
        for node in m.node_tree.nodes:
            if node.bl_idname == "ShaderNodeTexImage" and node.get(mx.CHECKER_BACKUP) is not None:
                name = str(node.get(mx.CHECKER_BACKUP) or "")
                path = str(node.get(mx.CHECKER_BACKUP_PATH) or "")
                img = bpy.data.images.get(name) if name else None
                if img is None and path:
                    try:
                        img = bpy.data.images.load(bpy.path.abspath(path), check_existing=True)
                    except RuntimeError:
                        img = None
                node.image = img
                if img is not None:
                    img.use_fake_user = False
                del node[mx.CHECKER_BACKUP]
                if mx.CHECKER_BACKUP_PATH in node:
                    del node[mx.CHECKER_BACKUP_PATH]
                n += 1
        tmp = _temp_checker_of(m)
        had = PROP_CHECKER_NODE in m
        if tmp is not None:
            m.node_tree.nodes.remove(tmp)
        for node in list(m.node_tree.nodes):           # orphans (renamed bookkeeping etc.)
            if node.get(mx.CHECKER_TEMP):
                m.node_tree.nodes.remove(node)
        if PROP_CHECKER_COLOR in m:
            vals = [float(c) for c in m[PROP_CHECKER_COLOR]]
            sh = mx.surface_shader(m)
            sock = mx._input(sh, mx.COLOR_INPUTS) if sh is not None else None
            if sock is not None and not sock.is_linked and len(vals) == len(sock.default_value):
                sock.default_value = vals
            del m[PROP_CHECKER_COLOR]
        if had:
            del m[PROP_CHECKER_NODE]
            n += 1
    return n


# --------------------------------------------------------------------------- UV editor / snapshot
def open_uv_editor(objects=None):
    """Best effort (UI only): edit-mode the meshes and turn the largest non-3D area into the UV Editor.
    Returns the area or None (e.g. in background mode)."""
    wm = bpy.context.window_manager
    if bpy.app.background or wm is None or not wm.windows:
        return None
    win = bpy.context.window or wm.windows[0]
    objs = _mesh_objects(objects or [])
    try:
        if objs:
            with bpy.context.temp_override(window=win):
                if bpy.context.mode != "OBJECT":
                    bpy.ops.object.mode_set(mode="OBJECT")
                for o in bpy.context.view_layer.objects:
                    o.select_set(o in objs)
                bpy.context.view_layer.objects.active = objs[0]
                bpy.ops.object.mode_set(mode="EDIT")
    except Exception:  # noqa: BLE001
        pass
    areas = [a for a in win.screen.areas if a.type != "VIEW_3D"] or list(win.screen.areas)
    if not areas:
        return None
    area = next((a for a in areas if a.type == "IMAGE_EDITOR"), None) or max(areas, key=lambda a: a.width * a.height)
    try:
        area.type = "IMAGE_EDITOR"
        area.ui_type = "UV"
    except Exception:  # noqa: BLE001
        return None
    return area


LINE_COLORS = {"white": (255, 255, 255), "black": (0, 0, 0), "red": (255, 40, 40)}


def _uv_layer(me):
    return me.uv_layers.active or (me.uv_layers[0] if len(me.uv_layers) else None)


def _faces_target(target):
    """``{object name: [ids] or None (all faces)}`` from a MaterialRow, a face dict or mesh objects."""
    if isinstance(target, MaterialRow):
        return dict(target.faces)
    if isinstance(target, dict):
        return dict(target)
    if isinstance(target, bpy.types.Object):
        target = [target]
    return {o.name: None for o in _mesh_objects(target)}


def uv_snapshot(target, out, size=2048, antialias=True, line_color="white"):
    """Write a PNG of the UV layout (0..1 tile, transparent background) and return its path.

    ``target``: a :class:`MaterialRow` (its faces), ``{object name: [face ids]}`` or mesh object(s).  ``out``: a
    ``.png`` path, or a folder (then ``<engine material name>_uv.png`` / ``<object>_uv.png``).  Rasterised in Python
    (numpy), so it works in background mode.
    """
    import numpy as np
    faces = _faces_target(target)
    if out.lower().endswith(".png"):
        path = out
    else:
        stem = target.engine_name if isinstance(target, MaterialRow) else sanitize_name(next(iter(faces), "uv"))
        path = os.path.join(out, "%s_uv.png" % stem)
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    size = max(8, int(size))
    ss = 2 if antialias else 1
    res = size * ss
    canvas = np.zeros((res, res), dtype=np.float32)
    segs = []
    for oname, ids in faces.items():
        obj = _obj(oname)
        if obj is None or obj.type != "MESH":
            continue
        _sync_edit(obj)
        me = obj.data
        layer = _uv_layer(me)
        if layer is None or not len(me.loops):
            continue
        uv = np.empty(len(me.loops) * 2, dtype=np.float64)
        layer.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        starts = np.empty(len(me.polygons), dtype=np.int64)
        totals = np.empty(len(me.polygons), dtype=np.int64)
        me.polygons.foreach_get("loop_start", starts)
        me.polygons.foreach_get("loop_total", totals)
        sel = range(len(me.polygons)) if ids is None else [i for i in ids if 0 <= i < len(me.polygons)]
        a_idx, b_idx = [], []
        for fi in sel:
            s, t = int(starts[fi]), int(totals[fi])
            for k in range(t):
                a_idx.append(s + k)
                b_idx.append(s + (k + 1) % t)
        if a_idx:
            segs.append((uv[a_idx], uv[b_idx]))
    for a, b in segs:
        # dedupe shared edges (same pair of UVs in either direction) to keep the work small
        key = np.round(np.concatenate([np.minimum(a, b), np.maximum(a, b)], axis=1) * res).astype(np.int64)
        _u, keep = np.unique(key, axis=0, return_index=True)
        a, b = a[keep] * res, b[keep] * res
        ln = np.ceil(np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])).astype(np.int64) + 1
        ln = np.minimum(ln, 4 * res)
        rep = np.repeat(np.arange(len(a)), ln)
        offs = np.arange(int(ln.sum())) - np.repeat(np.cumsum(ln) - ln, ln)
        t = offs / np.maximum(np.repeat(ln, ln) - 1, 1)
        px = a[rep, 0] + (b[rep, 0] - a[rep, 0]) * t
        py = a[rep, 1] + (b[rep, 1] - a[rep, 1]) * t
        ix = np.floor(px).astype(np.int64)
        iy = np.floor(py).astype(np.int64)
        ok = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        canvas[iy[ok], ix[ok]] = 1.0
    if ss > 1:
        canvas = canvas.reshape(size, ss, size, ss).mean(axis=(1, 3))
    r, g, b = LINE_COLORS.get(line_color, LINE_COLORS["white"])
    rgba = np.empty((size, size, 4), dtype=np.float32)
    rgba[..., 0] = r / 255.0
    rgba[..., 1] = g / 255.0
    rgba[..., 2] = b / 255.0
    rgba[..., 3] = canvas
    img = bpy.data.images.new("s2_uv_snapshot", size, size, alpha=True)
    try:
        img.pixels.foreach_set(rgba.ravel())          # Blender images start at the bottom row = v 0
        img.filepath_raw = path
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    if not os.path.isfile(path):
        raise RuntimeError("UV snapshot wrote nothing: %s" % path)
    return path


# --------------------------------------------------------------------------- checks
class CheckItem(object):
    """One finding.  ``items`` = ``{object name: [polygon ids]}`` (empty for non-component findings)."""

    def __init__(self, code, level, title, message="", items=None, shader=None):
        self.code = code
        self.level = level
        self.title = title
        self.message = message
        self.items = items or {}
        self.shader = shader

    @property
    def material(self):
        return self.shader

    @property
    def count(self):
        return sum(len(v) for v in self.items.values())

    def __repr__(self):
        return "CheckItem(%s %s n=%d)" % (self.code, self.level, self.count)


def _uv_shells(me, uv):
    """Shell id per loop: loops sharing a vertex and the same UV are connected (union-find)."""
    n = len(me.loops)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    verts = [0] * n
    me.loops.foreach_get("vertex_index", verts)
    seen = {}
    for li in range(n):
        key = (verts[li], round(uv[li][0], 6), round(uv[li][1], 6))
        o = seen.get(key)
        if o is None:
            seen[key] = li
        else:
            union(li, o)
    for p in me.polygons:
        s = p.loop_start
        for k in range(1, p.loop_total):
            union(s, s + k)
    return [find(i) for i in range(n)]


def check_uvs(meshes, margin=1e-4):
    """UV checks for ``meshes``; returns ``[CheckItem]`` (one per check, level ``ok`` when clean)."""
    no_uv, outside, flipped, zero, multi = {}, {}, {}, {}, {}
    per_mat = {}                                  # material name -> [(key, shell, polygon)]
    objs = _mesh_objects(meshes)
    for obj in objs:
        _sync_edit(obj)
        me = obj.data
        if len(me.uv_layers) > 1:
            multi[obj.name] = [l.name for l in me.uv_layers]
        layer = me.uv_layers[0] if len(me.uv_layers) else None
        if layer is None:
            if len(me.polygons):
                no_uv[obj.name] = list(range(len(me.polygons)))
            continue
        flat = [0.0] * (2 * len(me.loops))
        layer.data.foreach_get("uv", flat)
        uv = list(zip(flat[0::2], flat[1::2]))
        shells = _uv_shells(me, uv)
        slots = obj.material_slots
        fmats = _face_materials(obj)
        for p in me.polygons:
            s = p.loop_start
            poly = uv[s:s + p.loop_total]
            fl = texcheck.uv_face_flags(poly, margin=margin)
            fi = p.index
            if "outside" in fl:
                outside.setdefault(obj.name, []).append(fi)
            if "flipped" in fl:
                flipped.setdefault(obj.name, []).append(fi)
            if "zero" in fl:
                zero.setdefault(obj.name, []).append(fi)
            mi = fmats[fi]
            mat = slots[mi].material if 0 <= mi < len(slots) else None
            if mat is not None and "zero" not in fl:
                per_mat.setdefault(mat.name, []).append(((obj.name, fi), (obj.name, shells[s]), poly))
    overlaps = {}
    for _m, faces in per_mat.items():
        for oname, fi in texcheck.overlapping_faces(faces):
            overlaps.setdefault(oname, []).append(fi)

    def mk(code, level, title, msg, items):
        items = {k: sorted(set(v)) for k, v in items.items()}
        if not any(items.values()):
            return CheckItem(code, "ok", title, "none found", {})
        return CheckItem(code, level, title, msg, items)

    out = [
        mk("no_uvs", "error", "Faces without UVs",
           "These faces have no UV coordinates: the texture is undefined there (black/stretched in game).", no_uv),
        mk("outside_0_1", "warn", "UVs outside 0..1",
           "Deadlock tiles textures fine, but painting expects the 0..1 tile; UV snapshots cut these off.",
           outside),
        mk("flipped", "info", "Mirrored UV faces (negative area)",
           "Normal for symmetric models that share texture space between both halves. Only a concern for text/decals "
           "or if the normal map shading looks inverted on one side.",
           flipped),
        mk("zero_area", "warn", "Zero-area UV faces",
           "UV faces collapsed to a line/point: they show a single texel.", zero),
        mk("overlap", "info", "Overlapping UV shells (same material)",
           "Overlapping shells share texels (OK for mirrored/tiled parts, bad for unique painting). Approximate check.",
           overlaps),
    ]
    if multi:
        names = ", ".join("%s (%s)" % (k, ", ".join(v)) for k, v in multi.items())
        out.append(CheckItem("multi_uv_sets", "info", "Multiple UV sets",
                             "Only the first UV map (UV0) is used for the colour texture: %s" % names, {}))
    else:
        out.append(CheckItem("multi_uv_sets", "ok", "Multiple UV sets", "each mesh has a single UV map", {}))
    return out


def _flat_color(mat):
    c = mx._const_color(mat)
    return "%.2f %.2f %.2f" % tuple(c) if len(c) >= 3 else "grey"


def _alpha_items(row, path, info):
    m = row.material
    real, _cutout = mx.image_alpha_info(path)
    forced = row.settings.get("s2_alpha_test")
    hm, _w = mx.material_from_shader(m)
    base = "%s: " % m.name
    exp = ("Alpha test cuts pixels where the colour texture's alpha channel is low (leaves, hair cards, lace). "
           "Without it the alpha channel is ignored.")
    if hm.alpha_test and not real:
        return [CheckItem("tex_alpha", "warn", base + "alpha test is on but the colour texture has no transparent pixels",
                          exp + " Here nothing would be cut: turn alpha test off (or paint the alpha).", shader=m)]
    if hm.alpha_test:
        return [CheckItem("tex_alpha", "info", base + "alpha test on (%s): colour alpha cuts the mesh" % (
            "forced" if forced else "automatic"), exp, shader=m)]
    if real:
        return [CheckItem("tex_alpha", "info", base + "colour texture has alpha that is NOT used (alpha test off)",
                          exp + " If this alpha is a cut-out mask, switch alpha test to 'Force on'; if it is a "
                          "gloss/spec channel, ignore this.", shader=m)]
    if info.get("alpha"):
        return [CheckItem("tex_alpha", "info", base + "alpha channel present but fully opaque", exp, shader=m)]
    return []


def _image_size(path):
    try:
        img = bpy.data.images.load(path, check_existing=False)
    except RuntimeError:
        return None
    try:
        w, h = img.size
        return (w, h) if w and h else None
    finally:
        bpy.data.images.remove(img)


def check_textures(meshes):
    """Texture checks (missing files, size, format, alpha use) for every material of ``meshes``."""
    out = []
    for row in list_materials(meshes):
        m = row.material
        slots = [("color", row.color_node, row.color_path), ("normal", row.normal_node, row.normal_path)]
        if row.settings.get("s2_self_illum"):
            slots.append(("self-illum", True, mx._abs(row.settings["s2_self_illum"])))
        sizes = {}
        for role, node, p in slots:
            if role == "normal" and not node:
                continue
            if role == "color" and not node:
                out.append(CheckItem("tex_none", "info", "%s: no colour texture" % m.name,
                                     "the material uses a flat colour (%s)" % _flat_color(m), shader=m))
                continue
            info = texcheck.image_info(p) if p and os.path.isfile(p) else {}
            if p and os.path.isfile(p) and not info.get("width"):
                wh = _image_size(p)
                if wh:
                    info["width"], info["height"] = wh
            if info.get("width"):
                sizes[role] = (info["width"], info["height"])
            for lvl, msg in texcheck.texture_issues(p, info, role):
                out.append(CheckItem("tex_" + role, lvl, "%s: %s" % (m.name, msg), shader=m))
            if role == "color" and p and os.path.isfile(p):
                out.extend(_alpha_items(row, p, info))
        if "color" in sizes and "normal" in sizes and sizes["color"] != sizes["normal"]:
            out.append(CheckItem("tex_size_mismatch", "info", "%s: colour %dx%d vs normal %dx%d" % (
                (m.name,) + sizes["color"] + sizes["normal"]),
                "different sizes work, but same-size maps are normal practice", shader=m))
    if not out:
        out.append(CheckItem("tex_ok", "ok", "Textures", "no texture problems found"))
    return out


def select_items(items, add=False):
    """Select the faces of ``CheckItem``s.  Returns the number selected."""
    faces = {}
    for it in items:
        for o, ids in it.items.items():
            faces.setdefault(o, []).extend(ids)
    return _select_faces(faces, add=add)
