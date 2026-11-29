"""Blender materials -> :class:`pipeline.materials.HeroMaterial` (+ the ``.vmat`` export).

Works on ordinary artist materials, not only imported Source models.  For every material we look at the shader
plugged into the Material Output's Surface (Principled BSDF, Diffuse, Emission, ... through Mix Shader) and find

* a colour image: an Image Texture node (possibly behind Mix / Hue-Saturation / Gamma / Invert / Curves / ...
  utility nodes) connected to ``Base Color`` / ``Color``;
* a tangent-space normal map: Image Texture -> Normal Map node -> ``Normal`` (a Bump node fed by an image whose
  name says ``normal``, or an image wired straight into ``Normal`` also count);
* transparency: a link into ``Alpha`` => alpha test; otherwise a colour image whose alpha channel looks like a
  cut-out mask (mostly 0 or 255);
* emission: an image on ``Emission Color`` => self illumination mask;
* constants: ``Metallic``, ``Roughness`` (only when changed from Blender's 0.5 default: a new Principled BSDF would
  otherwise override the Deadlock default 0.75), the constant ``Base Color`` when there is no image.

Per-material overrides are custom properties on the Material (edited in the Textures & UVs panel, see
``pipeline.texcheck.S2_SETTINGS``): ``s2_alpha_test`` (absent = automatic, 0/1 = forced), ``s2_double_sided``,
``s2_roughness``, ``s2_metalness``, ``s2_outline_tint`` (colour), ``s2_outline_strength``, ``s2_rim_light``,
``s2_self_illum`` (emissive mask path), and ``s2_material_path`` / ``s2_material_name``.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile

import bpy

from ..core.pipeline import materials as mat_mod
from ..core.pipeline.materials import HeroMaterial, sanitize_name
from ..core.pipeline.texcheck import S2_SETTINGS
from . import importer

__all__ = ["material_from_shader", "assign_material_paths", "materials_of_meshes", "shader_material_name",
           "export_materials", "image_alpha_info", "get_s2_settings", "set_s2_setting", "clear_s2_settings",
           "file_path", "color_image_node", "normal_image_node", "surface_shader", "prepare_image", "to_png"]

COLOR_INPUTS = ("Base Color", "Color")
NORMAL_INPUTS = ("Normal",)
ALPHA_INPUTS = ("Alpha",)
EMIT_INPUTS = ("Emission Color", "Emission")
GOOD_EXT = (".png", ".tga", ".jpg", ".jpeg", ".psd", ".tif", ".tiff")
CHECKER_TEMP = "s2_checker_temp"          # on a temporary checker Image Texture node
CHECKER_BACKUP = "s2_checker_backup"      # on an Image Texture node showing the checker: original image name
CHECKER_BACKUP_PATH = "s2_checker_backup_path"
BLENDER_DEFAULT_ROUGHNESS = 0.5
_PASS_THROUGH = {"ShaderNodeMix", "ShaderNodeMixRGB", "ShaderNodeHueSaturation", "ShaderNodeGamma",
                 "ShaderNodeInvert", "ShaderNodeRGBCurve", "ShaderNodeBrightContrast", "ShaderNodeSeparateColor",
                 "ShaderNodeCombineColor", "ShaderNodeValToRGB", "ShaderNodeRGBToBW", "ShaderNodeMath",
                 "ShaderNodeClamp", "ShaderNodeMapRange", "NodeReroute", "ShaderNodeSeparateRGB",
                 "ShaderNodeCombineRGB"}


# --------------------------------------------------------------------------- node graph helpers
def _nodes(mat):
    return mat.node_tree.nodes if mat is not None and mat.node_tree is not None else []


def _input(node, names):
    for n in names:
        s = node.inputs.get(n)
        if s is not None:
            return s
    return None


def _upstream(socket):
    if socket is None or not socket.is_linked:
        return None
    for lk in socket.links:
        if lk.is_valid and not lk.is_muted:
            return lk.from_node
    return None


def surface_shader(mat):
    """The BSDF node feeding the active Material Output (through Mix / Add Shader), or the first Principled."""
    nodes = _nodes(mat)
    outs = [n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    out = next((n for n in outs if getattr(n, "is_active_output", False)), outs[0] if outs else None)
    node = _upstream(out.inputs.get("Surface")) if out is not None else None
    depth = 0
    while node is not None and node.bl_idname in ("ShaderNodeMixShader", "ShaderNodeAddShader") and depth < 6:
        nxt = None
        for s in node.inputs:
            if s.type == "SHADER" and s.is_linked:
                nxt = _upstream(s)
                break
        node, depth = nxt, depth + 1
    if node is None:
        node = next((n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    return node


def _find_image_node(node, depth=0, seen=None, include_checker=False):
    """Follow ``node`` upstream through utility nodes until an Image Texture node is found."""
    if node is None or depth > 6:
        return None
    seen = seen if seen is not None else set()
    if node.name in seen:
        return None
    seen.add(node.name)
    if node.bl_idname == "ShaderNodeTexImage":
        if node.get(CHECKER_TEMP) and not include_checker:
            return None                   # viewport checker preview, never exported
        return node
    if node.bl_idname in _PASS_THROUGH:
        for s in node.inputs:
            f = _find_image_node(_upstream(s), depth + 1, seen, include_checker)
            if f is not None:
                return f
    return None


def _image_of_input(mat, names, include_checker=False):
    sh = surface_shader(mat)
    if sh is None:
        return None
    return _find_image_node(_upstream(_input(sh, names)), include_checker=include_checker)


def color_image_node(mat, include_checker=False):
    """Image Texture node giving the material's colour (or None)."""
    return _image_of_input(mat, COLOR_INPUTS, include_checker)


def _is_tangent_normal_name(path):
    base = os.path.basename(path or "").lower()
    return bool(re.search(r"(^|[_\-.\s])(n|nrm|nor|norm|normal|normalmap|bump)([_\-.\s]|$)", base))


def normal_image_node(mat):
    """``(Image Texture node, Normal Map / Bump node or None)`` of the tangent-space normal map, or (None, None)."""
    sh = surface_shader(mat)
    if sh is None:
        return None, None
    up = _upstream(_input(sh, NORMAL_INPUTS))
    if up is None:
        return None, None
    if up.bl_idname == "ShaderNodeNormalMap":
        return _find_image_node(_upstream(up.inputs.get("Color"))), up
    if up.bl_idname == "ShaderNodeBump":
        f = _find_image_node(_upstream(up.inputs.get("Height")))
        if f is not None and _is_tangent_normal_name(_raw_image_path(f.image)):
            return f, up
        return None, None
    return _find_image_node(up), None


def _raw_image_path(img):
    if img is None:
        return ""
    p = img.filepath_raw or img.filepath or ""
    return p


def _abs(p, lib=None):
    if not p:
        return ""
    try:
        q = bpy.path.abspath(p, library=lib)
    except Exception:  # noqa: BLE001
        q = p
    return os.path.normpath(q)


def file_path(node_or_image):
    """Absolute, existing image path of an Image Texture node or an Image (or '').  A node currently showing the
    checker preview resolves to its real texture."""
    img = node_or_image
    if isinstance(node_or_image, bpy.types.Node):
        if node_or_image.get(CHECKER_BACKUP_PATH) is not None:
            p = _abs(str(node_or_image.get(CHECKER_BACKUP_PATH) or ""))
            return p if p and os.path.isfile(p) else ""
        img = getattr(node_or_image, "image", None)
    if img is None:
        return ""
    p = _abs(_raw_image_path(img), img.library)
    if p and os.path.isfile(p):
        return p
    return ""


def raw_file_path(node):
    """Image path of a node as stored (also when the file is missing); checker backups resolved."""
    if node is None:
        return ""
    if node.get(CHECKER_BACKUP_PATH) is not None:
        return _abs(str(node.get(CHECKER_BACKUP_PATH) or ""))
    img = getattr(node, "image", None)
    return _abs(_raw_image_path(img), img.library if img else None) if img else ""


# --------------------------------------------------------------------------- images
_ALPHA_CACHE = {}


def image_alpha_info(path):
    """(has_alpha_channel_values, cutout_like).  ``cutout_like`` = a meaningful share of transparent pixels
    and few semi-transparent ones, i.e. the alpha is a mask rather than a gloss/specular map."""
    try:
        key = (os.path.normcase(os.path.abspath(path)), os.path.getmtime(path), os.path.getsize(path))
    except OSError:
        return False, False
    if key in _ALPHA_CACHE:
        return _ALPHA_CACHE[key]
    res = _alpha_info_uncached(path)
    _ALPHA_CACHE[key] = res
    return res


def _alpha_info_uncached(path):
    img = None
    try:
        import numpy as np
        img = bpy.data.images.load(path, check_existing=False)
        w, h = img.size
        if img.channels != 4 or w * h == 0:
            return False, False
        if max(w, h) > 2048:
            k = 2048.0 / max(w, h)
            img.scale(max(1, int(w * k)), max(1, int(h * k)))
            w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
    except Exception:  # noqa: BLE001
        return False, False
    finally:
        if img is not None:
            try:
                bpy.data.images.remove(img)
            except Exception:  # noqa: BLE001
                pass
    a = np.rint(px[3::4][::5] * 255.0)
    n = float(len(a) or 1)
    low = float((a < 128).sum()) / n
    mid = float(((a >= 16) & (a <= 240)).sum()) / n
    return (low > 0.0 or mid > 0.0), (low >= 0.005 and mid < 0.25)


def to_png(path, out_dir=None):
    """Write ``path`` (any format Blender reads) as PNG next to it (or in ``out_dir``).  Returns the new path."""
    out_dir = out_dir or os.path.dirname(path)
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + ".png")
    img = bpy.data.images.load(path, check_existing=False)
    try:
        _ = img.pixels[0] if len(img.pixels) else None      # force the pixels to load before saving
        if img.size[0] == 0:
            raise RuntimeError("Blender cannot read %s" % path)
        img.filepath_raw = dst
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    return dst


def prepare_image(path, out_dir):
    """Return a path with an extension the compiler reads, converting exotic formats to PNG."""
    ext = os.path.splitext(path)[1].lower()
    if ext in GOOD_EXT:
        return path
    try:
        return to_png(path, out_dir)
    except Exception:  # noqa: BLE001
        return path


# --------------------------------------------------------------------------- names
def shader_material_name(mat):
    """Original material name (``s2_material_name`` property or the Material name, ``_mat`` suffix dropped)."""
    v = mat.get(importer.MAT_NAME)
    if v:
        return str(v)
    n = mat.name
    return n[:-4] if n.endswith("_mat") and len(n) > 4 else n


# --------------------------------------------------------------------------- s2 settings
def _flag_prop(mat, key):
    v = mat.get(key)
    if v is None:
        return None
    try:
        return bool(v)
    except (TypeError, ValueError):
        return None


def _float_prop(mat, key):
    v = mat.get(key)
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _color_prop(mat, key):
    v = mat.get(key)
    if v is None:
        return None
    try:
        vals = [float(c) for c in v]
        return tuple(vals[:3]) if len(vals) >= 3 else None
    except (TypeError, ValueError):
        return None


def get_s2_settings(mat):
    """``{key: value-or-None}`` for every ``s2_*`` setting (``None`` = not set = automatic/default)."""
    out = {}
    for key, (kind, _d, _lo, _hi) in S2_SETTINGS.items():
        if kind == "bool":
            out[key] = _flag_prop(mat, key)
        elif kind == "float":
            out[key] = _float_prop(mat, key)
        elif kind == "color":
            out[key] = _color_prop(mat, key)
        else:
            v = mat.get(key)
            out[key] = str(v) if v else None
    return out


def set_s2_setting(mat, key, value):
    """Write one setting (``value=None`` removes the property again = automatic/default)."""
    if key not in S2_SETTINGS:
        raise KeyError(key)
    kind, _d, lo, hi = S2_SETTINGS[key]
    if value is None or (kind == "path" and not value):
        if key in mat:
            del mat[key]
        return
    if kind == "bool":
        mat[key] = bool(value)
    elif kind == "float":
        mat[key] = min(max(float(value), lo), hi)
    elif kind == "color":
        mat[key] = [min(max(float(c), lo), hi) for c in list(value)[:3]]
    else:
        mat[key] = str(value).replace("\\", "/")


def clear_s2_settings(mat):
    """Remove every ``s2_*`` override (alpha test, double sided, roughness, ... back to automatic)."""
    for key in S2_SETTINGS:
        set_s2_setting(mat, key, None)


# --------------------------------------------------------------------------- material -> HeroMaterial
def _const_color(mat):
    sh = surface_shader(mat)
    if sh is not None:
        s = _input(sh, COLOR_INPUTS)
        if s is not None and not s.is_linked and hasattr(s, "default_value"):
            try:
                return tuple(float(c) for c in list(s.default_value)[:3])
            except TypeError:
                pass
    if mat is not None and sh is None:
        return tuple(float(c) for c in mat.diffuse_color[:3])
    return ()


def _const_float(mat, name, default):
    sh = surface_shader(mat)
    if sh is None:
        return default
    s = sh.inputs.get(name)
    if s is not None and not s.is_linked and hasattr(s, "default_value"):
        try:
            return float(s.default_value)
        except TypeError:
            pass
    return default


def material_from_shader(mat, name=None, image_dir=None):
    """Build a :class:`HeroMaterial` from a Blender material.  Returns ``(material, warnings)``."""
    warnings = []
    label = mat.name
    hm = HeroMaterial(name=name or sanitize_name(shader_material_name(mat)))
    image_dir = image_dir or os.path.join(tempfile.gettempdir(), "source2_tools", "s2_converted")

    cf = color_image_node(mat)
    color_has_alpha = cutout = False
    if cf is not None:
        p = file_path(cf)
        if p:
            hm.color = prepare_image(p, image_dir)
            color_has_alpha, cutout = image_alpha_info(p)
        else:
            warnings.append("%s: colour texture is missing on disk (%s)" % (label, raw_file_path(cf) or "no image"))
    if not hm.color:
        hm.color_value = _const_color(mat)
        if not hm.color_value:
            warnings.append("%s: no colour texture; using a grey placeholder" % label)

    nf, _nm = normal_image_node(mat)
    if nf is not None:
        npth = file_path(nf)
        if npth:
            hm.normal = prepare_image(npth, image_dir)

    s2 = get_s2_settings(mat)
    ef = _image_of_input(mat, EMIT_INPUTS)
    if s2["s2_self_illum"]:
        sp = _abs(s2["s2_self_illum"])
        if os.path.isfile(sp):
            hm.self_illum = prepare_image(sp, image_dir)
        else:
            warnings.append("%s: self-illum mask is missing on disk (%s)" % (label, s2["s2_self_illum"]))
    elif ef is not None and file_path(ef):
        hm.self_illum = prepare_image(file_path(ef), image_dir)

    sh = surface_shader(mat)
    connected = bool(sh is not None and any(_upstream(_input(sh, (a,))) is not None for a in ALPHA_INPUTS))
    override = s2["s2_alpha_test"]
    hm.alpha_test = override if override is not None else (connected or (bool(hm.color) and cutout))
    if hm.alpha_test and not hm.color:
        hm.alpha_test = False
        warnings.append("%s: transparency without a colour texture ignored" % label)
    elif override and hm.color and not color_has_alpha:
        warnings.append("%s: alpha test is forced on but the colour texture has no transparent pixels" % label)
    hm.double_sided = bool(s2["s2_double_sided"])

    hm.metalness = min(max(_const_float(mat, "Metallic", 0.0), 0.0), 1.0)
    rough = _const_float(mat, "Roughness", None)
    if rough is not None and abs(rough - BLENDER_DEFAULT_ROUGHNESS) > 1e-6:
        hm.roughness = min(max(rough, 0.0), 1.0)
    # explicit Deadlock settings win over whatever the shader happens to offer
    if s2["s2_roughness"] is not None:
        hm.roughness = s2["s2_roughness"]
    if s2["s2_metalness"] is not None:
        hm.metalness = s2["s2_metalness"]
    if s2["s2_outline_tint"] is not None:
        hm.outline_tint = tuple(s2["s2_outline_tint"])
    if s2["s2_outline_strength"] is not None:
        hm.outline_mask = s2["s2_outline_strength"]
    if s2["s2_rim_light"] is not None:
        hm.rim_light = s2["s2_rim_light"]
    return hm, warnings


# --------------------------------------------------------------------------- meshes -> materials -> vmat
def materials_of_meshes(meshes):
    """``{Material: [mesh objects]}`` for every material used by a face of ``meshes`` (sorted by name)."""
    found = {}
    for obj in meshes:
        if obj is None or obj.type != "MESH":
            continue
        slots = obj.material_slots
        if not slots:
            continue
        me = obj.data
        used = set()
        if len(me.polygons):
            idx = [0] * len(me.polygons)
            me.polygons.foreach_get("material_index", idx)
            used = set(idx)
        for i in sorted(used):
            if 0 <= i < len(slots) and slots[i].material is not None:
                m = slots[i].material
                lst = found.setdefault(m.name, (m, []))[1]
                if obj not in lst:
                    lst.append(obj)
    return {found[k][0]: found[k][1] for k in sorted(found)}


def assign_material_paths(mats, material_dir_rel):
    """Set ``s2_material_path`` = ``<dir>/<sanitized name>.vmat`` on every material (unique stems).

    Returns ``{material name: content-relative vmat path}``.
    """
    material_dir_rel = material_dir_rel.replace("\\", "/").strip("/")
    used = {}
    out = {}
    for m in sorted(mats, key=lambda x: x.name):
        base = stem = sanitize_name(shader_material_name(m))
        k = 2
        while stem in used and used[stem] != m.name:
            stem = "%s_%d" % (base, k)
            k += 1
        used[stem] = m.name
        rel = "%s/%s.vmat" % (material_dir_rel, stem)
        m[importer.MAT_PATH] = rel
        out[m.name] = rel
    return out


def export_materials(meshes, content_root, material_dir_rel, log=None):
    """Write one ``.vmat`` (+ copied images) per material used by ``meshes`` into ``content_root``.

    Each material's ``s2_material_path`` is set to the written content-relative path.
    Returns ``{material name: content-relative vmat path}``.  Warnings go to ``log`` (callable) if given.
    """
    log = log or (lambda _m: None)
    material_dir_rel = material_dir_rel.replace("\\", "/").strip("/")
    mats = list(materials_of_meshes(meshes))
    planned = assign_material_paths(mats, material_dir_rel)
    written = {}
    tmp = os.path.join(content_root, "_converted_textures")
    for m in sorted(mats, key=lambda x: x.name):
        stem = os.path.splitext(planned[m.name].rsplit("/", 1)[-1])[0]
        hm, warns = material_from_shader(m, name=stem, image_dir=tmp)
        for w in warns:
            log("WARNING: " + w)
        rel = mat_mod.write_vmat(hm, content_root, material_dir_rel)
        assert rel == planned[m.name], (rel, planned[m.name])
        written[m.name] = rel
        log("material %s -> %s%s%s" % (m.name, rel, " [alpha test]" if hm.alpha_test else "",
                                      " [normal]" if hm.normal else ""))
    if os.path.isdir(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
    return written
