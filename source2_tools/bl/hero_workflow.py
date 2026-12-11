"""A whole Deadlock model swap in Blender (what the sidebar buttons call).

    import_hero("necro", ws)                  -> collection "necro_hero" (decompiled hero, LOD0 meshes, one armature)
    import_custom_model(path, hero_col)       -> collection "<model>_custom", sized and turned to match the hero
    swap(custom_col, hero_col)                -> collection "necro_swap" (meshes bound to the fitted "necro_fit")
    validate_swap(swap_col)                   -> [(severity, message, components)]
    build_mod(swap_col, "my_mod", install=1)  -> BuildResult (DMX + vmats + vmdl + compile + vpk [+ install])

Everything also runs in background Blender, so it is tested and scriptable without the UI.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import traceback

import bpy

from ..core import bonemap_guess, fitting
from ..core import scene as S
from ..core.formats import dmx_model
from ..core.pipeline.materials import sanitize_name
from ..core.pipeline.decompile import find_hero_vmdl as _find_vmdl
from . import exporter, groups, importer, model_import, rig

__all__ = ["WorkflowError", "BuildResult", "import_hero", "hero_info", "hero_skeleton", "list_hero_meshes",
           "default_replace_meshes", "default_replace_list", "prop_meshes", "swap_has_weapon", "import_custom_model",
           "adopt_meshes", "swap", "find_group", "list_available_heroes", "validate_swap", "build_mod",
           "load_custom_scene", "bone_map_for", "short_code", "add_physics", "physics_map", "without_fingers"]

WEAPON_WORDS = ("weapon",)
WEAPON_BONE = "weapon"
ATTR_MESH = "s2_hero_mesh"           # vmdl render-mesh name of a hero mesh object
ATTR_BONE_MAP = "s2_bone_map"        # JSON {custom bone: hero bone} on a custom collection
ATTR_SOURCE, ATTR_FIT, ATTR_MOD = "s2_source", "s2_fit", "s2_mod_name"
ATTR_PHYS_MAP = "s2_phys_map"        # JSON {custom bone: physics bone added to the fit skeleton} on a custom collection
ADDON_PREFIX = "dlblend_"
_LOADERS = {".dmx": ("dmx_model", "load_scene"), ".smd": ("smd", "read_smd"), ".mdl": ("mdl", "load_scene")}
COMPILED_EXTS = (".vmdl_c", ".vpk")         # converted to glTF by core.pipeline.model_convert
SUPPORTED = tuple(sorted(set(_LOADERS) | set(model_import.BLENDER_EXTS) | set(COMPILED_EXTS)))


class WorkflowError(RuntimeError):
    pass


def _say(log, msg):
    if log:
        log(msg)


def _step(progress, frac, text):
    if progress:
        progress(frac, text)


def short_code(codename):
    """``"hero_necro"`` / ``"necro"`` -> ``"necro"``."""
    c = (codename or "").strip()
    return c[5:] if c.lower().startswith("hero_") else c


def find_group(kind, codename=None):
    return groups.find_group(kind, codename)


_OUTLINE_WORDS = {"ol", "outline", "outlines", "edgeline"}


def _is_outline(material_name):
    """True for the inverted-hull outline shells toon models ship with (``OL``, ``Outline``, ``OH_Outline_Material``)."""
    words = [w for w in re.split(r"[^a-z]+", (material_name or "").casefold()) if w]
    return any(w in _OUTLINE_WORDS for w in words)


def _png_has_alpha(path):
    """True when the image at ``path`` has real (non-opaque) alpha pixels; unreadable formats -> True."""
    if not path or not os.path.isfile(path):
        return False
    try:
        from .materials_export import image_alpha_info
        return bool(image_alpha_info(path)[0])
    except Exception:  # noqa: BLE001
        return True


# --------------------------------------------------------------------------- hero
def hero_info(col):
    """``{codename, workspace, vmdl, hero_dir, vmdl_rel, group}`` of a hero / swap / fit collection (or {})."""
    if col is None:
        return {}
    code = groups.get_str(col, groups.ATTR_CODE)
    if not code:
        return {}
    hero_dir = groups.get_str(col, groups.ATTR_DIR)
    vmdl = groups.get_str(col, groups.ATTR_VMDL)
    rel = os.path.relpath(vmdl, hero_dir).replace("\\", "/") if vmdl and hero_dir else ""
    return {"codename": code, "workspace": groups.get_str(col, groups.ATTR_WS), "vmdl": vmdl, "hero_dir": hero_dir,
            "vmdl_rel": rel, "group": col}


def _require_info(col):
    info = hero_info(col)
    if not info:
        raise WorkflowError("%s is not a hero/swap collection made by Source2 Tools." % getattr(col, "name", col))
    return info


def hero_armature(hero_col):
    arm = groups.armature_of(hero_col) if hero_col is not None else None
    if arm is None:
        raise WorkflowError("%s has no armature." % getattr(hero_col, "name", hero_col))
    return arm


def hero_skeleton(hero_col):
    """The hero skeleton read back from its armature as a ``scene.Skeleton`` (Source space)."""
    return exporter.collect_skeleton(hero_armature(hero_col))[0]


def _hero_workspace_dir(workspace_root, code):
    return os.path.join(workspace_root, code, "decompiled")


def default_replace_meshes(names):
    """LOD0 mesh names to replace by default: everything except weapons."""
    return [n for n in names if not any(w in n.lower() for w in WEAPON_WORDS)]


_BODY_BONE = re.compile(r"^(root|pelvis|hip|spine|chest|neck|head|jaw|eye|brow|lip|mouth|cheek|nose|tongue|ear|"
                        r"tail|clavicle|scapula|shoulder|arm|elbow|hand|finger|thumb|leg|knee|ankle|ball|foot|toe|"
                        r"hat|hair|cloth|clothes|skirt|coat|cape|belt|breast|belly|eyelid|lid)s?(?![a-z])", re.I)


def _weight_sums(obj, arm):
    """{s2 bone name: summed weight} of a mesh's vertex groups that name a bone of ``arm``."""
    names = {b.name: rig.s2_name(b) for b in arm.data.bones} if arm is not None else {}
    idx = {g.index: names.get(g.name) for g in obj.vertex_groups}
    out = {}
    for v in obj.data.vertices:
        for g in v.groups:
            n = idx.get(g.group)
            if n:
                out[n] = out.get(n, 0.0) + g.weight
    return out


def prop_meshes(hero_col):
    """vmdl names of hero meshes that are props (ability items...): mostly skinned to non-body bones, like
    Rem's ``pillow_*`` / ``balloon_*``."""
    if hero_col is None:
        return set()
    sums = {}
    arm = groups.armature_of(hero_col)
    for m in groups.meshes_of(hero_col):
        tot = _weight_sums(m, arm)
        key = m.get(ATTR_MESH) or m.name
        acc = sums.setdefault(key, [0.0, 0.0])
        acc[0] += sum(w for n, w in tot.items() if _BODY_BONE.match(n))
        acc[1] += sum(tot.values())
    return {k for k, (body, total) in sums.items() if total > 0 and body / total < 0.5}


def swap_has_weapon(swap_col=None):
    """True when the swapped model carries its own weapon (a mesh skinned >0.5 to the ``weapon`` bone)."""
    swap_col = swap_col or find_group("swap")
    if swap_col is None:
        return False
    for m in groups.meshes_of(swap_col):
        arm = groups.mesh_armature(m)
        if arm is None:
            continue
        wb = next((b.name for b in arm.data.bones if rig.s2_name(b) == WEAPON_BONE), None)
        g = m.vertex_groups.get(wb) if wb else None
        if g is None:
            continue
        for v in m.data.vertices:
            for e in v.groups:
                if e.group == g.index and e.weight > 0.5:
                    return True
    return False


def default_replace_list(names, hero_col=None, swap_col=None):
    """Hero meshes replaced by default: everything but weapons and props, plus the weapons when the model brings
    its own (:func:`swap_has_weapon`)."""
    try:
        props = prop_meshes(hero_col)
    except Exception:  # noqa: BLE001
        props = set()
    out = [n for n in default_replace_meshes(names) if n not in props]
    try:
        own_weapon = swap_has_weapon(swap_col)
    except Exception:  # noqa: BLE001
        own_weapon = False
    if own_weapon:
        out += [n for n in names if n not in out and any(w in n.lower() for w in WEAPON_WORDS)]
    return out


def list_hero_meshes(codename, workspace_root, hero_col=None, swap_col=None):
    """``[(vmdl mesh name, dmx filename, replace_by_default)]`` for the LOD0 render meshes of a decompiled hero."""
    from ..core.pipeline import vmdl
    code = short_code(codename)
    info = hero_info(hero_col)
    path = info.get("vmdl") if info.get("codename") == code else ""
    if not path or not os.path.isfile(path):
        path = _find_vmdl(_hero_workspace_dir(workspace_root, code), code)
    if not path:
        return []
    doc = vmdl.load(path)
    rows = [(n, f) for n, f in vmdl.list_render_meshes(doc) if vmdl.lod_of(n)[1] == 0]
    keep = set(default_replace_list([n for n, _f in rows], hero_col, swap_col))
    return [(n, f, n in keep) for n, f in rows]


def import_hero(codename, workspace_root, deadlock_root=None, s2v=None, log=None, progress=None, force=False):
    """Decompile (cached) and import a hero: collection ``<code>_hero`` with every LOD0 render mesh on ONE
    armature.  Returns dict(group, armature, meshes, vmdl, codename, hero_dir, cached)."""
    from ..core.pipeline import decompile, heroes, paths, vmdl

    code = short_code(codename)
    if not code:
        raise WorkflowError("No hero selected.")
    name = "%s_hero" % code
    old = find_group("hero", code)
    if old is not None:
        if not force:
            _say(log, "%s already in the scene (use force to re-import)" % old.name)
            info = hero_info(old)
            return {"group": old, "armature": groups.armature_of(old), "meshes": groups.meshes_of(old),
                    "vmdl": info.get("vmdl", ""), "codename": code, "hero_dir": info.get("hero_dir", ""),
                    "cached": True}
        groups.delete_group(old)
    hero_dir = _hero_workspace_dir(workspace_root, code)
    vmdl_path = _find_vmdl(hero_dir, code)
    cached = bool(vmdl_path)
    if not vmdl_path:
        st = paths.Settings()
        dl = deadlock_root or st.deadlock_root()
        s2v = s2v or st.source2viewer()
        if not dl:
            raise WorkflowError("Deadlock folder not found (Settings).")
        hero = heroes.find_hero(heroes.list_heroes(dl, s2v, include_unreleased=True), code)
        if hero is None:
            raise WorkflowError("Hero %r not found in Deadlock." % codename)
        _step(progress, 0.02, "Decompiling %s (Source2Viewer, can take a minute)..." % hero.display_name)
        _say(log, "decompiling %s -> %s" % (hero.model_path, hero_dir))
        vmdl_path = decompile.decompile_hero_model(dl, hero.model_path, hero_dir, s2v)
    else:
        _say(log, "using cached decompile: %s" % vmdl_path)
    doc = vmdl.load(vmdl_path)
    rows = [(n, f) for n, f in vmdl.list_render_meshes(doc) if vmdl.lod_of(n)[1] == 0]
    if not rows:
        raise WorkflowError("The hero's vmdl lists no render meshes.")
    by_file = {}
    for n, f in rows:
        by_file.setdefault(f, []).append(n)
    col = groups.new_group(name, "hero")
    arm = None
    imported, cache = [], {}
    for k, (fname, names) in enumerate(by_file.items()):
        _step(progress, 0.1 + 0.85 * k / float(len(by_file)),
              "Importing %s (%d/%d)" % (os.path.basename(fname), k + 1, len(by_file)))
        dmx = os.path.join(hero_dir, *fname.split("/"))
        if not os.path.isfile(dmx):
            _say(log, "WARNING: missing mesh file %s" % dmx)
            continue
        sc = dmx_model.load_scene(dmx)
        res = importer.import_scene(sc, {"name": name, "textures": False, "collection": col, "merge_into": arm,
                                         "material_cache": cache})
        arm = arm or res["armature"]
        for obj in res["meshes"]:
            if not obj.name.startswith(code):
                obj.name = "%s_%s" % (code, obj.name)
            obj[ATTR_MESH] = names[0]
            imported.append(obj)
        _say(log, "%s: %d meshes" % (os.path.basename(fname), len(res["meshes"])))
    if not imported:
        groups.delete_group(col)
        raise WorkflowError("No hero mesh could be imported.")
    for a, v in ((groups.ATTR_CODE, code), (groups.ATTR_WS, os.path.abspath(workspace_root)),
                 (groups.ATTR_VMDL, os.path.abspath(vmdl_path)), (groups.ATTR_DIR, os.path.abspath(hero_dir))):
        groups.set_str(col, a, v)
    _step(progress, 1.0, "Hero imported")
    return {"group": col, "armature": arm, "meshes": imported, "vmdl": vmdl_path, "codename": code,
            "hero_dir": hero_dir, "cached": cached}


def list_available_heroes(workspace_root, deadlock_root=None, s2v=None, include_unreleased=False, refresh=False):
    """``[(codename, display name)]`` from Deadlock's hero table; falls back to heroes already decompiled."""
    from ..core.pipeline import heroes, paths
    st = paths.Settings()
    dl = deadlock_root or st.deadlock_root()
    out = []
    if dl:
        try:
            for h in heroes.list_heroes(dl, s2v or st.source2viewer(), include_unreleased=include_unreleased,
                                        refresh=refresh):
                out.append((h.short_name, h.display_name))
        except (OSError, RuntimeError, ValueError) as e:      # moved / broken Deadlock folder: use the cache
            print("[Source2] hero list from Deadlock failed (%s); using decompiled heroes" % e)
    if not out and os.path.isdir(workspace_root):
        for d in sorted(os.listdir(workspace_root)):
            if _find_vmdl(_hero_workspace_dir(workspace_root, d), d):
                out.append((d, d))
    return out


# --------------------------------------------------------------------------- custom model
def load_custom_scene(path, log=None, tex_cache=None, model=None):
    """Read a model file as a ``scene.Scene``.  ``model``: which ``.vmdl_c`` of a ``.vpk`` to read."""
    import importlib
    ext = os.path.splitext(path)[1].lower()
    if ext in COMPILED_EXTS:
        from ..core.pipeline import model_convert
        out = os.path.join(tex_cache or tempfile.mkdtemp(prefix="s2model_"), "source2")
        _say(log, "converting %s with Source2Viewer" % (model or os.path.basename(path)))
        path = model_convert.to_glb(path, out, model=model)
        ext = ".glb"
    if ext in model_import.BLENDER_EXTS:
        return model_import.load_scene(path, log=log, tex_cache=tex_cache)
    if ext not in _LOADERS:
        raise WorkflowError("Unsupported model format %r (use %s)." % (ext, ", ".join(SUPPORTED)))
    mod, fn = _LOADERS[ext]
    return getattr(importlib.import_module("..core.formats." + mod, __package__), fn)(path)


def _resolve_source1_textures(scene, path, tex_dir, log=None):
    """Convert the VMT/VTF textures of an MDL's materials to PNG.  Returns ``{material index: vmt flags}``."""
    from ..core.formats import mdl, vmt
    flags = {}
    root = mdl._find_materials_root(path) if path.lower().endswith(".mdl") else None
    if not root:
        return flags
    for i, m in enumerate(scene.materials):
        p = m.path or ""
        rel = p[len("materials/"):] if p.lower().startswith("materials/") else p
        vp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(vp):
            _say(log, "WARNING: no VMT for material %s (%s)" % (m.name, p))
            continue
        try:
            m.textures = vmt.resolve_textures(vp, root, tex_dir)
            flags[i] = vmt.material_flags(vmt.read_vmt(vp))
        except Exception as e:  # noqa: BLE001
            _say(log, "WARNING: textures of %s failed: %s" % (m.name, e))
    return flags


def _load_bone_map(name_or_map):
    from . import skin_tools
    return skin_tools.load_bone_map(name_or_map) if isinstance(name_or_map, str) else dict(name_or_map or {})


def import_custom_model(path, hero_col, bone_map_name="valvebiped_to_deadlock", fit=True, log=None,
                        progress=None, rotate_z=None, name=None, omit_outline=False, model=None):
    """Load a model, convert its textures, turn / size / place it like the hero and import it as
    ``<model>_custom``.  ``model``: which ``.vmdl_c`` of a ``.vpk`` to import.
    Returns dict(group, armature, meshes, fit, scene)."""
    info = _require_info(hero_col)
    stem = sanitize_name(name or os.path.splitext(os.path.basename(model or path))[0])
    tex_dir = os.path.join(info["workspace"], info["codename"], "textures", stem)
    _step(progress, 0.05, "Reading %s" % os.path.basename(model or path))
    scene = load_custom_scene(path, log=log, tex_cache=tex_dir, model=model)
    idle = bonemap_guess.drop_idle_copies(scene)
    if idle:
        _say(log, "left out %d bones of an unused copy of the skeleton" % idle)
    _step(progress, 0.3, "Converting textures")
    flags = _resolve_source1_textures(scene, path, tex_dir, log)
    fit_res, used_map = None, {}
    if fit:
        bm = _load_bone_map(bone_map_name)
        if scene.skeleton.bones:
            hero_names = [b.name for b in hero_skeleton(hero_col).bones]
            bm, kind = bonemap_guess.best_map(scene.skeleton, hero_names, bm)
            if kind == "guessed":
                _say(log, "fit: bones recognised by name: %d (%s)" % (
                    len(bm), ", ".join("%s>%s" % kv for kv in list(bm.items())[:12])))
            used_map = bm
            _step(progress, 0.45, "Fitting to the hero")
            fit_res = fitting.fit_custom_to_hero(scene, hero_skeleton(hero_col), bm, rotate_z=rotate_z)
            if fit_res.mirrored:
                used_map = fitting.swap_sides(used_map)
            for n in fit_res.notes:
                _say(log, "fit: " + n)
            _say(log, "fit: rotate %.1f deg, scale %.4f, offset (%.2f, %.2f)" % (
                fit_res.rotate_z, fit_res.scale, fit_res.translate[0], fit_res.translate[1]))
        else:
            _say(log, "model has no skeleton: not fitted")
    elif rotate_z is not None:
        S.transform_scene(scene, rotate_z_deg=rotate_z)
    _step(progress, 0.6, "Creating Blender objects")
    res = importer.import_scene(scene, {"name": "%s_custom" % stem, "kind": "custom", "textures": True,
                                        "normal_maps": True})
    if omit_outline:
        import bmesh
        outline_materials = {mat for mat, src in zip(res["materials"], scene.materials) if _is_outline(src.name)}
        for obj in res["meshes"]:
            slots = {i for i, slot in enumerate(obj.material_slots) if slot.material in outline_materials}
            if not slots:
                continue
            bm = bmesh.new()
            try:
                bm.from_mesh(obj.data)
                faces = [f for f in bm.faces if f.material_index in slots]
                bmesh.ops.delete(bm, geom=faces, context="FACES")
                bm.to_mesh(obj.data)
                _say(log, "%s: omitted %d outline faces" % (obj.name, len(faces)))
            finally:
                bm.free()
    for i, mat in enumerate(res["materials"]):
        fl = flags.get(i)
        if not fl:
            continue
        color_tex = scene.materials[i].textures.get("color", "") if i < len(scene.materials) else ""
        # VMTs often set $alphatest on materials whose texture has no alpha; that gives speckled holes in game
        if (fl.get("alphatest") or fl.get("translucent")) and _png_has_alpha(color_tex):
            mat["s2_alpha_test"] = True
        if fl.get("nocull"):
            mat["s2_double_sided"] = True
    col = res["collection"]
    groups.set_str(col, ATTR_SOURCE, os.path.abspath(path))
    groups.copy_hero_info(hero_col, col)
    if fit and scene.skeleton.bones:
        groups.set_str(col, ATTR_BONE_MAP, json.dumps(used_map))
    if fit_res is not None:
        groups.set_str(col, ATTR_FIT, json.dumps({"rotate_z": fit_res.rotate_z, "scale": fit_res.scale,
                                                  "translate": list(fit_res.translate)}))
    _step(progress, 1.0, "Custom model imported")
    return {"group": col, "armature": res["armature"], "meshes": res["meshes"], "fit": fit_res, "scene": scene}


def adopt_meshes(meshes, name=None):
    """Put meshes the artist already has in the file into a ``<name>_custom`` collection."""
    meshes = [m for m in (meshes or []) if m.type == "MESH"]
    if not meshes:
        raise WorkflowError("Select one or more meshes first.")
    col = groups.new_group("%s_custom" % sanitize_name(name or meshes[0].name), "custom")
    arms = []
    for m in meshes:
        a = groups.mesh_armature(m)
        if a is not None and a not in arms:
            arms.append(a)
        groups.link(m, col)
    for a in arms:
        groups.link(a, col)
    return {"group": col, "meshes": meshes}


def without_fingers(bone_map):
    """``bone_map`` without its finger entries: finger weights then fall back to the hand, so the hands keep
    their modelled shape instead of following the hero's finger animation (hands hidden in long sleeves...)."""
    return {k: v for k, v in bone_map.items() if not str(v).lower().startswith("finger_")}


def physics_map(custom_col):
    """``{custom bone: physics bone added to the fit skeleton}`` stored by :func:`add_physics` (or {})."""
    raw = groups.get_str(custom_col, ATTR_PHYS_MAP) if custom_col is not None else ""
    try:
        m = json.loads(raw) if raw else {}
    except ValueError:
        m = {}
    return m if isinstance(m, dict) else {}


def bone_map_for(custom_col, hero_col, preset="valvebiped_to_deadlock", physics=True):
    """The bone map stored at import, else the preset or one guessed from the model's bone names.  With
    ``physics`` the model's physics bones (:func:`add_physics`) map to the bones added for them."""
    m = _body_map_for(custom_col, hero_col, preset)
    if physics:
        extra = physics_map(custom_col)
        if extra:
            m = dict(m)
            m.update(extra)
    return m


def add_physics(custom_col, hero_col, fit_arm, bone_map=None, kinds=None, log=None):
    """Carry the model's own hair / cloth / jiggle bones into the swap: they are added to the fit skeleton as extra
    bones (the hero's bones are untouched) and remembered on ``custom_col``, so BIND keeps their weights and Build
    writes their cloth chains.  Call it after the skeleton was fitted.

    Returns dict(chains, rigid, map {custom bone: fit bone}, bones)."""
    from . import physics
    custom_arm = groups.armature_of(custom_col)
    out = {"chains": [], "rigid": [], "map": {}, "bones": 0}
    if custom_arm is None or fit_arm is None:
        return out
    old = physics_map(custom_col)
    src = bone_map if bone_map is not None else _body_map_for(custom_col, hero_col)
    base = {k: v for k, v in src.items() if old.get(k) != v}
    physics.remove_chains(fit_arm, None)
    from ..core.pipeline import vmdl
    path = hero_info(hero_col).get("vmdl")
    native = {}
    if path and os.path.isfile(path):
        joint_names = {name.casefold(): name for name in vmdl.cloth_joint_names(vmdl.load(path), hero_info(hero_col).get("hero_dir") or "")}
        for b in custom_arm.data.bones:
            target = joint_names.get(rig.s2_name(b).casefold())
            if target and target in fit_arm.data.bones and b.name not in base and rig.s2_name(b) not in base:
                native[b.name] = target
    base.update(native)
    chains, rigid = physics.detect(custom_arm, fit_arm, base, kinds=kinds)
    extra = physics.add_to_fit(fit_arm, custom_arm, chains, base)
    extra.update(native)
    groups.set_str(custom_col, ATTR_PHYS_MAP, json.dumps(extra))
    out.update(chains=chains, rigid=rigid, map=extra, bones=sum(len(c.joints) for c in chains))
    if chains:
        per = {}
        for c in chains:
            per[c.kind] = per.get(c.kind, 0) + 1
        _say(log, "physics: %d chain(s) kept from the model (%s), %d bones added to the skeleton" % (
            len(chains), ", ".join("%d %s" % (v, k) for k, v in sorted(per.items())), out["bones"]))
    else:
        _say(log, "physics: the model has no hair / cloth bones to keep")
    return out


def _body_map_for(custom_col, hero_col, preset="valvebiped_to_deadlock"):
    preset_map = _load_bone_map(preset)
    raw = groups.get_str(custom_col, ATTR_BONE_MAP) if custom_col is not None else ""
    if raw:
        try:
            m = json.loads(raw)
            if m:
                return m
        except ValueError:
            pass
    arm = groups.armature_of(custom_col) if custom_col is not None else None
    if arm is None or hero_col is None:
        return preset_map
    sk = exporter.collect_skeleton(arm)[0]
    for b in sk.bones:
        b.name = bonemap_guess.clean_name(b.name)
    m, kind = bonemap_guess.best_map(sk, [b.name for b in hero_skeleton(hero_col).bones], preset_map)
    if kind == "guessed":
        back = {bonemap_guess.clean_name(rig.s2_name(b)): rig.s2_name(b) for b in arm.data.bones}
        m = {back.get(k, k): v for k, v in m.items()}
        groups.set_str(custom_col, ATTR_BONE_MAP, json.dumps(m))
    return m


# --------------------------------------------------------------------------- swap
def _material_dir(info, mod_slug):
    base = os.path.dirname(info["vmdl_rel"]).strip("/") or "models/heroes_wip/%s" % info["codename"]
    return "%s/materials/%s" % (base, mod_slug)


def _finish_swap(result_meshes, info, custom_col, hero_col, mod_name, hide_sources, log):
    from . import materials_export
    code = info["codename"]
    result_meshes, proxies = list(result_meshes), []
    old = find_group("swap", code)
    if old is not None:
        from . import physics
        proxies = [m for m in groups.meshes_of(old) if physics.is_proxy(m)]
        arm = groups.mesh_armature(result_meshes[0])
        for m in proxies:
            importer.bind(m, arm)
        for m in groups.meshes_of(old):
            if m not in result_meshes and m not in proxies:
                bpy.data.objects.remove(m, do_unlink=True)
        bpy.data.collections.remove(old)
    col = groups.new_group("%s_swap" % code, "swap")
    groups.copy_hero_info(hero_col, col)
    for m in result_meshes + proxies:
        groups.link(m, col)
    src = groups.get_str(custom_col, ATTR_SOURCE)
    default_mod = os.path.splitext(os.path.basename(src))[0] if src else custom_col.name.replace("_custom", "")
    slug = sanitize_name(mod_name or default_mod)
    groups.set_str(col, ATTR_MOD, slug)
    mats = materials_export.materials_of_meshes(result_meshes)
    paths = materials_export.assign_material_paths(list(mats), _material_dir(info, slug))
    _say(log, "tagged %d material(s): %s" % (len(paths), ", ".join(sorted(os.path.basename(p) for p in paths.values()))))
    if hide_sources:
        custom_col.hide_viewport = True
        for m in groups.meshes_of(hero_col):
            m.hide_set(True)
    return col


def swap(custom_col, hero_col, bone_map="valvebiped_to_deadlock", meshes=None, mod_name=None, log=None,
         progress=None, hide_sources=True, scale_model=True, bind_method="retarget", physics=True,
         loose_hands=False, smooth_cloth=2):
    """Model swap: the hero armature is copied to ``<code>_fit`` and fitted onto the model (same bone names,
    hierarchy and order), the meshes are bound to it and grouped as ``<code>_swap``.  The mesh stays exactly as
    authored (``scale_model`` first scales the whole model to the hero's proportions, recommended).
    ``physics``: keep the model's own hair / cloth / jiggle bones as extra bones (:func:`add_physics`).
    ``loose_hands``: fingers follow the hand instead of the hero's finger animation (:func:`without_fingers`).
    ``smooth_cloth``: smoothing passes over the weights of skirts, coats and sleeves (0 = keep them as they are).
    Returns dict(group, meshes, fit, fallbacks, materials, scale, physics)."""
    from . import skeleton_fit
    info = _require_info(hero_col)
    old_phys = physics_map(custom_col)
    bm = {k: v for k, v in _load_bone_map(bone_map).items() if old_phys.get(k) != v}
    phys = None
    cmeshes = list(meshes) if meshes else groups.meshes_of(custom_col)
    if not cmeshes:
        raise WorkflowError("%s contains no meshes." % custom_col.name)
    hero_arm = hero_armature(hero_col)
    custom_arm = groups.armature_of(custom_col)
    skinned, bare, on_hero = [], [], []
    for m in cmeshes:
        a = groups.mesh_armature(m)
        if a is None or not m.vertex_groups:
            bare.append(m)
        elif a is hero_arm:
            on_hero.append(m)
        else:
            skinned.append(m)
    factor = 1.0
    if scale_model and skinned and custom_arm is not None:
        _step(progress, 0.1, "Scaling the model to the hero's proportions")
        factor = skeleton_fit.scale_model_to_hero(custom_col, hero_col, bm)
        _say(log, "scale model to hero: x%.4f" % factor)
    _step(progress, 0.25, "Creating the fit skeleton")
    fit = skeleton_fit.create_fit_skeleton(hero_col)
    fit_arm = fit["armature"]
    if skinned and custom_arm is not None:
        _step(progress, 0.35, "Fitting the hero skeleton onto the model")
        r = skeleton_fit.auto_fit(fit_arm, custom_arm, bm)
        _say(log, "fit skeleton: %d mapped bones placed on the model, %d placed relative to them" % (
            r["mapped"], r["unmapped"]))
        if physics:
            phys = add_physics(custom_col, hero_col, fit_arm, bm, log=log)
            bm = dict(bm)
            bm.update(phys["map"])
    else:
        _say(log, "the model has no skeleton: the fit skeleton stays at the hero's proportions (fit it by hand)")
    result, fallbacks = [], []
    if skinned:
        _step(progress, 0.55, "Binding to the fit skeleton (the model's own weights through the bone map)")
        r = skeleton_fit.bind_to_fit(skinned, fit_arm, "retarget", without_fingers(bm) if loose_hands else bm,
                                     hero_col)
        result += r["meshes"]
        fallbacks = r.get("fallbacks", [])
    if on_hero:
        ident = {rig.s2_name(b): rig.s2_name(b) for b in hero_arm.data.bones}
        result += skeleton_fit.bind_to_fit(on_hero, fit_arm, "retarget", ident, hero_col)["meshes"]
    if bare:
        method = bind_method if bind_method in ("hero_transfer", "auto") else "hero_transfer"
        _step(progress, 0.75, "Binding unskinned meshes (%s)" % method)
        result += skeleton_fit.bind_to_fit(bare, fit_arm, method, bm, hero_col)["meshes"]
        _say(log, "%d unskinned mesh(es) bound by %s" % (len(bare), method))
    if not result:
        raise WorkflowError("Nothing was bound.")
    if phys and phys["chains"] and smooth_cloth:
        from . import physics as phys_mod
        k = phys_mod.smooth_weights(fit_arm, result, iterations=smooth_cloth)
        _say(log, "physics: weights of %d cloth vertices smoothed" % k)
    col = _finish_swap(result, info, custom_col, hero_col, mod_name, hide_sources, log)
    _step(progress, 1.0, "Swap done")
    from . import materials_export
    mats = {materials_export.shader_material_name(m): m.get(importer.MAT_PATH, "")
            for m in materials_export.materials_of_meshes(result)}
    return {"group": col, "meshes": groups.meshes_of(col), "fit": fit_arm, "fit_group": fit.get("collection"),
            "fallbacks": fallbacks, "materials": mats, "scale": factor, "physics": phys}


def swap_meshes(swap_col):
    """The meshes of the model itself: everything in the swap but its cloth proxies."""
    from . import physics
    return [m for m in groups.meshes_of(swap_col) if not physics.is_proxy(m)]


def validate_swap(swap_col, max_influences=4):
    """Pre-export checks of every mesh in the swap collection against the hero skeleton names."""
    from . import skeleton_fit, validate
    info = _require_info(swap_col)
    hero = find_group("hero", info["codename"])
    names = [rig.s2_name(b) for b in groups.armature_of(hero).data.bones] if hero and groups.armature_of(hero) else None
    meshes = swap_meshes(swap_col)
    issues = validate.validate_meshes(meshes, names, max_influences)
    if hero is not None:
        hero_arm = groups.armature_of(hero)
        seen = set()
        for m in meshes:
            arm = groups.mesh_armature(m)
            if arm is None or arm is hero_arm or arm.name in seen:
                continue
            seen.add(arm.name)
            for e in skeleton_fit.validate_fit_skeleton(arm, hero_arm):
                issues.append((validate.ERROR, e, [arm.name]))
    return issues


# --------------------------------------------------------------------------- build
def _check_model(scene, twins, hero_col, info, st, log):
    """``core.checks`` of the mesh about to be compiled, tried on the hero's idle animation."""
    from ..core import checks
    from ..core.pipeline import anim_export
    if hero_col is None:
        return []
    idle = None
    try:
        ws, dl = info["workspace"], st.deadlock_root()
        name = checks.pick_idle(c.name for c in anim_export.list_clips(info["codename"], ws, dl))
        if name:
            idle = anim_export.load_clip(info["codename"], name, ws, dl, st.source2viewer())
    except Exception as e:  # noqa: BLE001
        log("no idle animation to try the model on (%s)" % str(e).splitlines()[0])
    return checks.check_model(scene, hero_skeleton(hero_col), twins, idle)


def _build_clips(code, info, deadlock_root, cs2_root, mod_dir, st, log, progress=None, problems=None):
    """Compile the animations made to replace the hero's (``anim.replacements``): ``{game path: file}``."""
    from ..core.pipeline import clips
    from . import anim
    tracks, own_length = {}, set()
    folder = os.path.dirname(info["vmdl_rel"]) + "/clips/"
    for name, (act, arm) in anim.replacements().items():
        owner = anim.codename_of(arm)
        if owner and short_code(owner) != short_code(code):
            continue
        moved = anim.moved_bones(act, arm)
        if moved:
            log("WARNING: the skeleton was fitted again after animation %s was made (%s): it will look different, "
                "make it again" % (name, ", ".join(moved[:4])))
        tracks[folder + name] = anim.sample_action(act, arm)
        if act.get(anim.PROP_OWN_LENGTH):
            own_length.add(folder + name)
        log("animation %s: %s" % (name, act.name))
    if not tracks:
        return {}
    _step(progress, 0.88, "Compiling animations")
    return clips.compile_clips(deadlock_root, cs2_root, tracks, os.path.join(mod_dir, "clips_src"),
                               st.source2viewer(), log, own_length, problems)


class BuildResult(object):
    def __init__(self):
        self.ok = False
        self.mod_dir = ""
        self.addon = ""
        self.vmdl_rel = ""
        self.dmx_rel = ""
        self.materials = []
        self.vpk = ""
        self.installed = ""
        self.compiled = 0
        self.failed = 0
        self.errors = []
        self.warnings = []
        self.checks = []             # what looks wrong with the mod, for the user
        self.log = []
        self.replaced = []
        self.physics = {}
        self.exported = ""

    def __repr__(self):
        return "BuildResult(ok=%s, vpk=%r, installed=%r, errors=%d)" % (self.ok, self.vpk, self.installed,
                                                                         len(self.errors))


def _copy_workspace(src, dst, skip_files):
    """Copy the decompiled hero workspace, skipping DMX files in ``skip_files`` (content-relative)."""
    skip = set(f.lower() for f in skip_files)
    n = 0
    for dp, _dn, fns in os.walk(src):
        rel_dir = os.path.relpath(dp, src)
        for fn in fns:
            rel = fn if rel_dir == "." else os.path.join(rel_dir, fn).replace("\\", "/")
            if rel.replace("\\", "/").lower() in skip:
                continue
            d = os.path.join(dst, rel_dir, fn)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copyfile(os.path.join(dp, fn), d)
            n += 1
    return n


def export_build(mod_dir, ship, out_dir):
    """Copy a build into ``out_dir``: ``content/`` the ModelDoc sources (vmdl, DMX, vmat, textures),
    ``game/`` the compiled files of the VPK (``ship``: ``{game path: file}``).  Returns ``out_dir``."""
    content = os.path.join(out_dir, "content")
    for dp, _dn, fns in os.walk(mod_dir):
        for fn in fns:
            if fn.endswith(".vpk") or fn == "compile.log":
                continue
            d = os.path.join(content, os.path.relpath(os.path.join(dp, fn), mod_dir))
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copyfile(os.path.join(dp, fn), d)
    for rel, src in ship.items():
        d = os.path.join(out_dir, "game", *rel.split("/"))
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(src, d)
    return out_dir


def build_mod(swap_col, mod_name, replace_meshes=None, install=False, log=None, progress=None, settings=None,
              jiggle_mode="chain", physics_stiffness=None, keep_shape=False,
              cloth_collision=False, export_dir="", cloth_sheets=False, wide_chains=False, physics_feel=None,
              body_collision=False, wind=0.0):
    """Export -> materials -> vmdl -> compile -> pack (-> install).  Never raises: see ``BuildResult``.
    Physics bones on the swap's skeleton (``bl.physics``) are written as cloth chains; ``jiggle_mode="jiggle"``
    writes ModelDoc JiggleBone nodes for the jiggle kinds instead, ``physics_stiffness`` = {kind: multiplier}.
    ``keep_shape``: the model keeps its own proportions in game (``core.proportions``).
    ``cloth_collision``: skirts and coats collide with capsules fitted to the model's legs.
    ``cloth_sheets``: skirts and coats are simulated as one surface (``core.cloth_proxy``); ``wide_chains``: tails,
    ribbons and accessories get a width that keeps them from twisting.
    ``export_dir``: also save the sources and compiled files to ``<export_dir>/<hero>_<mod>`` (``export_build``)."""
    from ..core.pipeline import compile as s2compile
    from ..core.pipeline import compiled, package, paths, vmdl
    from . import materials_export, physics, validate

    res = BuildResult()

    def say(msg):
        res.log.append(str(msg))
        _say(log, msg)

    try:
        t0 = time.time()
        st = settings or paths.Settings()
        info = _require_info(swap_col)
        code = info["codename"]
        slug = sanitize_name(mod_name)
        if not mod_name or not slug:
            raise WorkflowError("Enter a mod name.")
        dl, cs2 = st.deadlock_root(), st.cs2_root()
        if not dl or not cs2:
            raise WorkflowError("Deadlock / CS2 folders not found (Settings).")
        mod_dir = os.path.join(info["workspace"], code, "mod_%s" % slug)
        res.mod_dir = mod_dir
        res.addon = "%s%s_%s" % (ADDON_PREFIX, code, slug)
        s2compile.check_addon_name(res.addon)
        meshes = swap_meshes(swap_col)
        if not meshes:
            raise WorkflowError("%s contains no meshes." % swap_col.name)
        src_doc = vmdl.load(info["vmdl"])
        rows = [(n, f) for n, f in vmdl.list_render_meshes(src_doc) if vmdl.lod_of(n)[1] == 0]
        all_names = [n for n, _f in rows]
        if replace_meshes is None:
            replace_meshes = default_replace_list(all_names, find_group("hero", code), swap_col)
        repl = [n for n in replace_meshes if n in all_names]
        if not repl:
            raise WorkflowError("No hero mesh selected for replacement.")
        main = code if code in repl else repl[0]
        others = [n for n in repl if n != main]
        res.replaced = list(repl)
        vmdl_rel = info["vmdl_rel"]
        res.vmdl_rel = vmdl_rel
        dmx_rel = "%s/%s_%s.dmx" % (os.path.dirname(vmdl_rel), code, slug)
        res.dmx_rel = dmx_rel
        if os.path.isdir(mod_dir):
            shutil.rmtree(mod_dir, ignore_errors=True)
        os.makedirs(mod_dir)

        _step(progress, 0.06, "Writing materials")
        written = materials_export.export_materials(meshes, mod_dir, _material_dir(info, slug), log=say)
        res.materials = sorted(written.values())

        _step(progress, 0.1, "Validating")
        errs = [m for s_, m, _c in validate_swap(swap_col) if s_ == validate.ERROR]
        for m in errs:
            res.warnings.append(m)
            say("VALIDATION ERROR: " + m)
        if errs:
            raise WorkflowError("%d validation error(s); fix them before building: %s" % (len(errs),
                                                                                         "; ".join(errs[:8])))

        _step(progress, 0.12, "Exporting meshes to DMX")
        own_proxies = [m for m in groups.meshes_of(swap_col) if physics.is_proxy(m)]
        scene = exporter.export_scene(meshes + own_proxies)
        for w in getattr(scene, "warnings", []):
            say("export warning: " + w)
        twins = []
        if keep_shape:
            hero_col = find_group("hero", code)
            if hero_col is None:
                say("WARNING: keep shape needs the hero in the scene (Import hero); built without it")
            else:
                from ..core import proportions
                extra = set()
                for m in meshes:
                    a = groups.mesh_armature(m)
                    if a is not None:
                        extra.update(rig.s2_name(b) for b in physics.extra_bones(a))
                twins = proportions.keep_proportions(scene, hero_skeleton(hero_col), extra,
                                                     native_cloth=vmdl.cloth_joint_names(src_doc, info["hero_dir"]))
                say("keep shape: %d bones follow the hero's animation at the model's own proportions" % len(twins))
        own_proxies, scene.meshes[len(meshes):] = scene.meshes[len(meshes):], []
        arms = []
        for m in meshes:
            a = groups.mesh_armature(m)
            if a is not None and a not in arms:
                arms.append(a)
        proxies, proxied = [], set()
        for a in arms[:1]:
            for mesh, chains, back_solve in physics.cloth_proxies(scene, a, own_proxies, cloth_sheets,
                                                                  physics_stiffness, cloth_collision, physics_feel):
                rel = "%s/%s_%s_cloth%d.dmx" % (os.path.dirname(vmdl_rel), code, slug, len(proxies))
                proxies.append(("%s_cloth%d" % (slug, len(proxies)), rel, mesh, back_solve))
                proxied.update(chains)
                if not back_solve and not any("cloth_enable" in m.vertex_floats for m in scene.meshes):
                    say("WARNING: the cloth proxy %s moves nothing: weight it to physics bones, or paint "
                        "cloth_enable on the model too" % mesh.name)
        parts = {}
        if any(m.get(groups.PROP_SHOWN) for m in meshes):
            known = {(g, c) for g, choices in vmdl.body_groups(src_doc) for c in choices}
            always = []
            for obj, mesh in zip(meshes, list(scene.meshes)):
                group, *choices = (obj.get(groups.PROP_SHOWN) or "").split("|")
                choices = [c for c in choices if (group, c) in known]
                if choices:
                    parts.setdefault((group,) + tuple(sorted(choices)), []).append(mesh)
                else:
                    always.append(mesh)
            if not always:
                raise WorkflowError("All your meshes only show sometimes: leave the body always visible.")
        res.checks += _check_model(scene, twins, find_group("hero", code), info, st, say)
        dmx_path = os.path.join(mod_dir, *dmx_rel.split("/"))
        os.makedirs(os.path.dirname(dmx_path), exist_ok=True)
        if parts:
            scene.meshes = always
        dmx_model.save_scene(scene, dmx_path)
        part_files = []
        for k, (key, part) in enumerate(sorted(parts.items(), key=lambda t: t[0])):
            rel = "%s/%s_%s_part%d.dmx" % (os.path.dirname(vmdl_rel), code, slug, k)
            from ..core import scene as S_
            dmx_model.save_scene(S_.Scene(skeleton=scene.skeleton, meshes=part, materials=scene.materials),
                                 os.path.join(mod_dir, *rel.split("/")))
            part_files.append(("%s_part%d" % (slug, k), rel, key[0], key[1:]))
            say("shown only with %s: %s" % (", ".join(key[1:]), ", ".join(m.name for m in part)))
        say("exported %d mesh(es), %d verts, %d tris -> %s" % (
            len(scene.meshes), sum(len(m.positions) for m in scene.meshes), sum(len(m.faces) for m in scene.meshes),
            dmx_rel))

        _step(progress, 0.2, "Copying hero workspace")
        all_rows = vmdl.list_render_meshes(src_doc)
        drop = set(f for n, f in all_rows if vmdl.lod_of(n)[0] in repl)
        drop -= set(f for n, f in all_rows if vmdl.lod_of(n)[0] not in repl)
        say("copied %d workspace files (%d replaced mesh files skipped)" % (
            _copy_workspace(info["hero_dir"], mod_dir, drop), len(drop)))

        _step(progress, 0.4, "Editing the vmdl")
        vp = os.path.join(mod_dir, *vmdl_rel.split("/"))
        doc = vmdl.load(vp)
        vmdl.replace_render_meshes(doc, {main: dmx_rel}, lods="share")
        rm = []
        for n in others:
            rm += [n] + vmdl.lod_variants(doc, n)
        if rm:
            vmdl.remove_render_meshes(doc, rm)
        for name, rel, group, choices in part_files:
            vmdl.add_part(doc, name, rel, group, choices)
        stale = vmdl.remove_stale_proxies(doc, mod_dir, [dmx_rel] + [f[1] for f in part_files])
        if stale:
            say("removed the hero's own cloth: " + ", ".join(stale))
        for name, rel, mesh, back_solve in proxies:
            from ..core import cloth_proxy
            dmx_model.save_scene(cloth_proxy.proxy_scene(mesh, scene.skeleton),
                                 os.path.join(mod_dir, *rel.split("/")))
            vmdl.add_cloth_proxy(doc, name, rel, back_solve)
            say("cloth proxy %s: %d vertices" % (name, len(mesh.positions)))
        for t in twins:
            vmdl.add_orient_constraint(doc, t.name, t.source, t.position, S.quat_to_euler(t.rotation))
        for a in arms:
            if physics.extra_bones(a):
                res.physics = physics.write_vmdl(doc, a, meshes, jiggle_mode=jiggle_mode,
                                                 stiffness=physics_stiffness, capsules=cloth_collision,
                                                 twins=twins, proxied=proxied, wide=wide_chains, feel=physics_feel,
                                                 body=body_collision, wind=wind, log=say)
        vmdl.save(doc, vp)
        say("vmdl: %s -> %s; removed %s" % (main, dmx_rel, ", ".join(rm) or "nothing"))

        _step(progress, 0.5, "Compiling with resourcecompiler (this can take several minutes)...")
        say("compiling addon %s ..." % res.addon)
        cres = s2compile.compile_model(dl, cs2, mod_dir, vmdl_rel, addon=res.addon, custom_materials=res.materials,
                                       raise_on_error=False, check_meshes=[dmx_rel] + [f[1] for f in part_files])
        res.compiled, res.failed = cres.compiled, cres.failed
        say("compile ok=%s compiled=%s failed=%s" % (cres.ok, cres.compiled, cres.failed))
        res.warnings += list(cres.warnings)
        if not cres.ok:
            res.errors += list(cres.errors) or ["resourcecompiler failed"]
            lp = os.path.join(mod_dir, "compile.log")
            try:
                with open(lp, "w", encoding="utf-8") as fh:
                    fh.write(cres.log)
                say("compile log: " + lp)
            except OSError:
                pass
            return res

        driven = compiled.cloth_driven_bones(cres.vmdl_c, st.source2viewer())
        # our own sheets don't count: what they move by mistake is what this looks for
        allowed = {rig.s2_name(b) for a in arms for b in physics.extra_bones(a)}
        allowed |= vmdl.cloth_joint_names(doc, mod_dir, [p[0] for p in proxies])
        stolen = compiled.stolen_bones(driven or (), allowed)
        if stolen:
            raise WorkflowError("The cloth would take over the body (%s): the model would be stuck in its bind pose. "
                                "Check the weights of your cloth sheet." % ", ".join(stolen[:6]))
        frozen = compiled.frozen_bones(driven or (), scene.skeleton, [t.name for t in twins])
        if frozen:
            res.checks.append("Some parts hang from the hero's own cloth and will be stuck: " + ", ".join(frozen[:6]))
            say("WARNING: these parts hang from the hero's own cloth and won't follow the animation: "
                + ", ".join(frozen[:6]))

        _step(progress, 0.85, "Packing VPK")
        ship = package.build_ship_list(cres.game_dir, cres.vmdl_c, cres.custom_outputs, dl)
        ship.update(_build_clips(code, info, dl, cs2, mod_dir, st, say, progress, res.checks))
        for c in res.checks:
            say("CHECK: " + c)
        mod_id = "%s_%s" % (code, slug)
        addons = paths.deadlock_addons_dir(dl)
        pak_name = package.find_installed(dl, mod_id) or package.pick_pak_name(
            addons, st.get("pak_name") or "pak03_dir.vpk", vmdl_rel + "_c" if install else "")
        res.vpk = package.build_vpk(ship, os.path.join(mod_dir, pak_name), mod_name=mod_id)
        say("VPK %s (%d files, %d bytes)" % (res.vpk, len(ship), os.path.getsize(res.vpk)))
        if export_dir:
            _step(progress, 0.9, "Saving files")
            res.exported = export_build(mod_dir, ship, os.path.join(export_dir, mod_id))
            say("saved sources and compiled files to " + res.exported)
        if install:
            _step(progress, 0.95, "Installing into Deadlock")
            changed, backup = package.ensure_addons_searchpath(dl)
            say("gameinfo.gi: %s" % ("patched to mount citadel/addons (backup %s)" % backup if changed
                                     else "addons search path already present"))
            records = dict(st.get("installed_paks") or {})
            res.installed = package.install_vpk(res.vpk, dl, name=pak_name, overwrite=True,
                                                record=records.get(pak_name), mod_name=mod_id)
            say("installed " + res.installed)
            rec = package.file_fingerprint(res.installed)
            rec["mod"] = mod_id
            records[pak_name] = rec
            st.set("installed_paks", records)
            try:
                st.save()
            except OSError as e:
                say("WARNING: could not save settings: %s" % e)
        res.ok = True
        say("build finished in %.0fs" % (time.time() - t0))
        _step(progress, 1.0, "Done")
    except Exception as e:  # noqa: BLE001 - reported to the caller / log view
        res.ok = False
        res.errors.append("%s: %s" % (type(e).__name__, e))
        res.errors.append(traceback.format_exc())
        say("ERROR: %s" % e)
        say(traceback.format_exc())
    return res
