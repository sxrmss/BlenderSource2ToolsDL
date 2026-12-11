"""Edit a decompiled hero ``.vmdl`` (ModelDoc KV3) while leaving everything else untouched.

All functions take/return a :class:`source2_tools.formats.kv3.Document` and mutate it in place
(returning useful info).  Typical swap::

    doc = vmdl.load(path)
    vmdl.replace_render_meshes(doc, {"necro": "models/heroes_wip/necro/my_body.dmx"}, lods="remove")
    vmdl.remove_render_meshes(doc, ["head", "head_ui_grim"])
    vmdl.remove_cloth(doc)                      # optional: hair/skirt cloth no longer matches
    vmdl.save(doc, path)

Mesh names are the ``name`` of ``RenderMeshFile`` nodes (e.g. ``necro``, ``head``, ``necro_lod1``);
the same names are used by ``BodyGroupChoice.meshes`` and ``LODGroup.mesh_references``.
"""
from __future__ import annotations

import os
import re
from typing import Dict, Iterable, List, Optional, Tuple

from ..formats import kv3
from ..formats.kv3 import Document

_LOD_RE = re.compile(r"^(?P<base>.+?)_lod(?P<n>\d+)$")


def load(path: str) -> Document:
    return kv3.load(path)


def save(doc: Document, path: str) -> None:
    kv3.dump(doc, path)


# --------------------------------------------------------------------------- navigation
def _root_children(doc: Document) -> List[dict]:
    return doc.root["rootNode"]["children"]


def find_list(doc: Document, cls: str) -> Optional[dict]:
    """Top-level list node (``RenderMeshList``, ``LODGroupList``, ``BodyGroupList``...)."""
    for c in _root_children(doc):
        if isinstance(c, dict) and c.get("_class") == cls:
            return c
    return None


def _mesh_nodes(doc: Document) -> List[dict]:
    rml = find_list(doc, "RenderMeshList")
    return rml["children"] if rml else []


def list_render_meshes(doc: Document) -> List[Tuple[str, str]]:
    """``[(mesh name, dmx filename)]`` in file order."""
    return [(n.get("name", ""), n.get("filename", "")) for n in _mesh_nodes(doc)
            if n.get("_class") == "RenderMeshFile"]


def lod_of(name: str) -> Tuple[str, int]:
    """``"head_lod2" -> ("head", 2)``; names without suffix are LOD 0."""
    m = _LOD_RE.match(name)
    return (m.group("base"), int(m.group("n"))) if m else (name, 0)


def lod_variants(doc: Document, base: str) -> List[str]:
    """Names of the LOD>0 meshes of ``base`` (``base_lod1`` ...)."""
    out = []
    for name, _f in list_render_meshes(doc):
        b, n = lod_of(name)
        if n > 0 and b == base:
            out.append(name)
    return out


# --------------------------------------------------------------------------- mesh edits
def replace_render_meshes(doc: Document, mapping: Dict[str, str], lods: str = "keep",
                          strict: bool = True) -> List[str]:
    """Point ``RenderMeshFile`` nodes at new DMX files.

    ``mapping``: ``{mesh name or old filename: new filename}`` (new filenames are content-relative,
    forward slashes, e.g. ``models/heroes_wip/necro/necro_new.dmx``).
    ``lods``: what to do with the ``<name>_lodN`` meshes of every replaced mesh
        ``"keep"``   leave them (they still show the OLD mesh at distance),
        ``"share"``  point them at the same new file (LOD groups stay intact),
        ``"remove"`` delete them (see :func:`remove_render_meshes`).
    Returns the names of replaced meshes.  ``strict`` raises ``KeyError`` for unknown keys.
    """
    if lods not in ("keep", "share", "remove"):
        raise ValueError("lods must be keep/share/remove")
    by_name = {n["name"]: n for n in _mesh_nodes(doc) if n.get("_class") == "RenderMeshFile"}
    by_file: Dict[str, List[dict]] = {}
    for n in by_name.values():
        by_file.setdefault(n.get("filename", ""), []).append(n)
    replaced: List[str] = []
    for key, new_file in mapping.items():
        new_file = new_file.replace("\\", "/")
        targets = [by_name[key]] if key in by_name else list(by_file.get(key.replace("\\", "/"), []))
        if not targets:
            if strict:
                raise KeyError("no RenderMeshFile named / using %r" % key)
            continue
        for node in targets:
            node["filename"] = new_file
            replaced.append(node["name"])
            base, _n = lod_of(node["name"])
            variants = lod_variants(doc, base)
            if lods == "share":
                for v in variants:
                    by_name[v]["filename"] = new_file
            elif lods == "remove":
                remove_render_meshes(doc, variants)
    return replaced


def remove_render_meshes(doc: Document, names: Iterable[str]) -> List[str]:
    """Delete meshes by name and fix every reference (LODGroup mesh_references, BodyGroupChoice meshes).

    A body group choice that loses all meshes is kept with an empty list (= "nothing shown").
    LOD groups left with no meshes are removed.  Returns the removed names.
    """
    names = set(names)
    removed: List[str] = []
    rml = find_list(doc, "RenderMeshList")
    if rml:
        keep = []
        for n in rml["children"]:
            if n.get("_class") == "RenderMeshFile" and n.get("name") in names:
                removed.append(n["name"])
            else:
                keep.append(n)
        rml["children"][:] = keep
    lgl = find_list(doc, "LODGroupList")
    if lgl:
        groups = []
        for g in lgl["children"]:
            refs = g.get("mesh_references")
            if isinstance(refs, list):
                refs[:] = [r for r in refs if not (isinstance(r, dict) and r.get("mesh_name") in names)]
                if not refs:
                    continue  # empty LOD group
            groups.append(g)
        lgl["children"][:] = groups
    bgl = find_list(doc, "BodyGroupList")
    if bgl:
        for bg in bgl["children"]:
            for choice in bg.get("children", []):
                m = choice.get("meshes")
                if isinstance(m, list):
                    m[:] = [x for x in m if x not in names]
    return removed


def drop_lods(doc: Document) -> List[str]:
    """Remove every ``<name>_lodN`` (N>0) mesh and every LOD group but the first.

    All references (bodygroups, LOD groups) are cleaned up.  Returns removed mesh names.
    """
    victims = [n for n, _f in list_render_meshes(doc) if lod_of(n)[1] > 0]
    removed = remove_render_meshes(doc, victims)
    lgl = find_list(doc, "LODGroupList")
    if lgl and len(lgl["children"]) > 1:
        lgl["children"][:] = lgl["children"][:1]
    if lgl and lgl["children"]:
        lgl["children"][0]["switch_threshold"] = kv3.KFloat(0.0, "0.0")
    return removed


def share_lods(doc: Document) -> int:
    """Point every ``<base>_lodN`` mesh at ``<base>``'s file (keeps the LOD group structure)."""
    files = dict(list_render_meshes(doc))
    n_changed = 0
    for node in _mesh_nodes(doc):
        base, n = lod_of(node.get("name", ""))
        if n > 0 and base in files and node.get("filename") != files[base]:
            node["filename"] = files[base]
            n_changed += 1
    return n_changed


def add_render_mesh(doc: Document, name: str, filename: str, group: Optional[str] = None,
                    choice: Optional[str] = None, lod_group: int = 0) -> dict:
    """Add a new ``RenderMeshFile`` and reference it from a LODGroup (and optionally a bodygroup choice)."""
    rml = find_list(doc, "RenderMeshList")
    if rml is None:
        raise KeyError("no RenderMeshList in document")
    node = {"_class": "RenderMeshFile", "name": name, "filename": filename.replace("\\", "/")}
    rml["children"].append(node)
    lgl = find_list(doc, "LODGroupList")
    if lgl and len(lgl["children"]) > lod_group:
        lgl["children"][lod_group].setdefault("mesh_references", []).append({"mesh_name": name})
    if group:
        bgl = find_list(doc, "BodyGroupList")
        for bg in bgl["children"] if bgl else []:
            if bg.get("name") == group:
                for ch in bg.get("children", []):
                    if choice is None or ch.get("name") == choice:
                        ch.setdefault("meshes", []).append(name)
                        break
    return node


def set_material_remaps(doc: Document, remaps: Dict[str, str]) -> dict:
    """Material remaps via a ``DefaultMaterialGroup`` (``{"from.vmat": "to.vmat"}``, game paths).

    Creates a ``MaterialGroupList`` if needed; existing remaps for the same ``from`` are replaced.
    """
    kids = _root_children(doc)
    mgl = find_list(doc, "MaterialGroupList")
    if mgl is None:
        mgl = {"_class": "MaterialGroupList", "children": []}
        # Valve places it right after the mesh/LOD lists; position is not significant
        idx = next((i for i, c in enumerate(kids) if c.get("_class") == "LODGroupList"), len(kids) - 1) + 1
        kids.insert(idx, mgl)
    grp = next((g for g in mgl["children"] if g.get("_class") == "DefaultMaterialGroup"), None)
    if grp is None:
        grp = {"_class": "DefaultMaterialGroup", "remaps": [], "use_global_default": False,
               "global_default_material": ""}
        mgl["children"].append(grp)
    existing = {r.get("from"): r for r in grp["remaps"]}
    for src, dst in remaps.items():
        if src in existing:
            existing[src]["to"] = dst
        else:
            grp["remaps"].append({"from": src, "to": dst})
    return grp


# --------------------------------------------------------------------------- cloth
def list_cloth_chains(doc: Document) -> List[str]:
    return [n.get("name", "") for n in kv3.walk(doc) if n.get("_class") == "ClothChain"]


def cloth_joint_names(doc: Document, content_dir: str = "", skip: Iterable[str] = ()):
    """Joints whose motion the native cloth solver can drive. A fixed collision anchor
    still takes its pose from animation and can use the model's fitted proportions.
    ``content_dir``: where the document's files are, to also read what its cloth proxies drive;
    ``skip``: names of proxies to leave out."""
    names = {j["joint_name"] for n in kv3.walk(doc) if n.get("_class") == "ClothChain"
             for j in n.get("chain", {}).get("joints", []) if j.get("joint_name")
             and (j.get("simulate", True) or j.get("allow_rotation", False))}
    for n in kv3.walk(doc):
        cls = n.get("_class")
        if cls == "ClothNode" and (not n.get("is_static_node") or n.get("allow_rotation")):
            names.add(n.get("cloth_node_root_bone"))
        elif cls == "JiggleBone":
            names.add(n.get("jiggle_root_bone"))
        elif cls == "ClothProxyMeshFile" and content_dir and n.get("name") not in skip:
            names |= proxy_joints(n, content_dir)
    names.discard(None)
    names.discard("")
    return names


# --------------------------------------------------------------------------- cloth proxies
def list_cloth_proxies(doc: Document) -> List[dict]:
    return [n for n in kv3.walk(doc) if n.get("_class") == "ClothProxyMeshFile"]


def add_cloth_proxy(doc: Document, name: str, filename: str, back_solve: bool = True) -> dict:
    """Add (or replace) a cloth proxy mesh.  ``back_solve``: it moves the joints it is skinned to; otherwise it
    gets bones of its own, which the render meshes painted with ``cloth_enable`` follow."""
    lst = find_list(doc, "ClothProxyMeshList")
    if lst is None:
        lst = {"_class": "ClothProxyMeshList", "children": []}
        _root_children(doc).append(lst)
    softbody(doc)
    lst["children"][:] = [c for c in lst["children"] if c.get("name") != name]
    node = {"_class": "ClothProxyMeshFile", "name": name, "filename": filename.replace("\\", "/"),
            "import_scale": 1.0, "back_solve_joints": back_solve, "back_solve_joints_drive_meshes": back_solve,
            "flex_cloth_borders": False, "add_bones_to_render_mesh": not back_solve,
            "back_solve_influence_threshold": 0.05}
    lst["children"].append(node)
    return node


def proxy_joints(node: dict, content_dir: str):
    """Names of the joints a back-solving ``ClothProxyMeshFile`` drives: those its simulated vertices follow."""
    from ..formats import dmx_model
    path = os.path.join(content_dir, *node.get("filename", "").split("/"))
    if not node.get("back_solve_joints") or not os.path.isfile(path):
        return set()
    scene = dmx_model.load_scene(path)
    least = float(node.get("back_solve_influence_threshold", 0.05))
    out = set()
    for mesh in scene.meshes:
        enable = mesh.vertex_floats.get("cloth_enable") or [1.0] * len(mesh.positions)
        for on, weights in zip(enable, mesh.weights):
            if on > 0.0:
                out.update(scene.skeleton.bones[b].name for b, w in weights if w >= least)
    return out


def remove_stale_proxies(doc: Document, content_dir: str, own: Iterable[str] = ()) -> List[str]:
    """Remove the hero's cloth proxies that nothing follows any more once its meshes were replaced.

    A proxy stays when a render mesh of ``doc`` (read from ``content_dir``) carries painted cloth maps, or is
    skinned to a joint the proxy drives.  ``own``: mesh files of the swap, whose painted maps aren't for the hero's
    proxies.  Cloth elements tied to a removed proxy's vertices go with it.
    Returns the removed proxies' names."""
    from ..formats import dmx_model
    if not list_cloth_proxies(doc):
        return []
    used, painted = set(), False
    for f in mesh_files(doc):
        path = os.path.join(content_dir, *f.split("/"))
        if not os.path.isfile(path):
            continue
        scene = dmx_model.load_scene(path)
        for mesh in scene.meshes:
            painted = painted or (f not in own and "cloth_enable" in mesh.vertex_floats)
            used.update(scene.skeleton.bones[b].name.lower() for vw in mesh.weights for b, w in vw if w > 0.0)
    removed: List[str] = []

    def stale(n):
        if n.get("add_bones_to_render_mesh") and painted:
            return False
        return not any(j.lower() in used for j in proxy_joints(n, content_dir))

    def prune(children, drop):
        keep = []
        for c in children:
            if isinstance(c, dict) and drop(c):
                continue
            if isinstance(c, dict) and isinstance(c.get("children"), list):
                prune(c["children"], drop)
            keep.append(c)
        children[:] = keep

    def drop_proxy(n):
        if n.get("_class") == "ClothProxyMeshFile" and stale(n):
            removed.append(n.get("name", ""))
            return True
        return False

    prune(_root_children(doc), drop_proxy)
    if removed:
        # proxy vertices are numbered by proxy: every reference to one is now wrong
        prune(_root_children(doc), lambda n: str(n.get("_class", "")).startswith("Cloth") and any(
            isinstance(v, str) and v.startswith("$cloth_m") for v in n.values()))
    return removed


def remove_cloth(doc: Document, chains: Optional[Iterable[str]] = None, drop_softbody: bool = True) -> List[str]:
    """Remove ``ClothChain`` nodes (all, or the named ones).

    When every chain is gone and ``drop_softbody`` is set the whole ``Softbody`` node (cloth params,
    collision capsules...) is removed too.  Returns removed chain names.
    """
    wanted = None if chains is None else set(chains)
    removed: List[str] = []

    def prune(children: list) -> None:
        keep = []
        for ch in children:
            if isinstance(ch, dict) and ch.get("_class") == "ClothChain" and (wanted is None or ch.get("name") in wanted):
                removed.append(ch.get("name", ""))
                continue
            if isinstance(ch, dict) and isinstance(ch.get("children"), list):
                prune(ch["children"])
            keep.append(ch)
        children[:] = keep

    kids = _root_children(doc)
    for sb in [c for c in kids if c.get("_class") == "Softbody"]:
        prune(sb["children"])
        if drop_softbody and not any(n.get("_class") == "ClothChain" for n in kv3.walk(sb)):
            kids.remove(sb)
    return removed


def remove_softbody(doc: Document) -> bool:
    kids = _root_children(doc)
    sbs = [c for c in kids if c.get("_class") == "Softbody"]
    for sb in sbs:
        kids.remove(sb)
    return bool(sbs)


# --------------------------------------------------------------------------- constraints
def add_orient_constraint(doc: Document, slave: str, source: str, position, angles, weight: float = 1.0) -> dict:
    """Make bone ``slave`` copy the world orientation of bone ``source``.  ``position`` / ``angles``: the slave's
    model-space bind position and QAngle (ModelDoc stores them on the constraint)."""
    lst = find_list(doc, "AnimConstraintList")
    if lst is None:
        lst = {"_class": "AnimConstraintList", "children": []}
        _root_children(doc).append(lst)

    def slave_of(c):
        return next((x.get("parent_bone") for x in c.get("children", [])
                     if x.get("_class") == "AnimConstraintSlave"), None)

    lst["children"][:] = [c for c in lst["children"]
                          if not (c.get("_class") == "AnimConstraintOrient" and slave_of(c) == slave)]
    node = {
        "_class": "AnimConstraintOrient",
        "children": [
            {"_class": "AnimConstraintSlave", "parent_bone": slave, "weight": 1.0,
             "relative_origin": [float(c) for c in position], "relative_angles": [float(a) for a in angles]},
            {"_class": "AnimConstraintBoneInput", "parent_bone": source, "weight": float(weight),
             "relative_origin": [0.0, 0.0, 0.0], "relative_angles": [0.0, 0.0, 0.0]},
        ],
        "up_vector": [0.0, 0.0, 0.0],
    }
    lst["children"].append(node)
    return node


# --------------------------------------------------------------------------- physics bones (cloth chains, jiggle)
PHYSICS_FOLDER = "source2_tools"        # our chains / capsules live in this Folder of the Softbody node

# Deadlock's own defaults (what every hero's ClothParams node carries)
_CLOTH_PARAMS = {
    "default_stretch": 0.0, "additional_shear_stretch": 0.0, "extra_iterations": 0, "extra_goal_iterations": 0,
    "extra_pressure_iterations": 0, "goal_strength_bias": 0.0, "default_gravity_scale": 1.0,
    "default_vel_air_drag": 0.0, "default_exp_air_drag": 0.0, "velocity_smooth_rate": 0.0, "internal_pressure": 0.0,
    "windage": 0.0, "wind_drag": 0.0, "velocity_smooth_iterations": 0, "default_ground_friction": 0.0,
    "default_world_collision_penetration": 0.0, "add_world_collision_radius": 2.0, "local_force": 1.0,
    "local_rotation": 0.0, "add_curvature": 0.0, "quad_bend_tolerance": 0.05, "local_drag1": 0.0,
    "follow_the_lead": False, "use_per_node_local_force_and_rotation": False, "uninertial_rods": False,
    "explicit_masses": False, "unitless_damping": True, "force_world_collision_on_all_nodes": False,
    "new_style": True, "can_collide_with_world_hulls": False, "can_collide_with_world_meshes": False,
    "can_collide_with_world_capsule_and_spheres": False, "add_stiffness_rods": False, "rigid_edge_hinges": False,
    "add_bend_only_rods": False, "immovable": False,
}


def softbody(doc: Document, create: bool = True) -> Optional[dict]:
    """The ``Softbody`` node (cloth solver settings, chains, collision shapes); made when missing."""
    sb = find_list(doc, "Softbody")
    if sb is None and create:
        params = {"_class": "ClothParams"}
        params.update(_CLOTH_PARAMS)
        sb = {"_class": "Softbody", "children": [params], "motion_smooth_cdt": 0.0}
        _root_children(doc).append(sb)
    return sb


def _physics_folder(doc: Document) -> list:
    sb = softbody(doc)
    for c in sb["children"]:
        if isinstance(c, dict) and c.get("_class") == "Folder" and c.get("name") == PHYSICS_FOLDER:
            return c["children"]
    folder = {"_class": "Folder", "name": PHYSICS_FOLDER, "children": []}
    sb["children"].append(folder)
    return folder["children"]


def _chain_attrs(doc: Document):
    """ModelDoc's per-joint attribute table, copied from a chain the model already has (None without one)."""
    import copy
    for n in kv3.walk(doc):
        if n.get("_class") == "ClothChain" and isinstance(n.get("chain"), dict) and n["chain"].get("attrs"):
            return copy.deepcopy(n["chain"]["attrs"])
    return None


def add_cloth_chain(doc: Document, name: str, joints: List[dict]) -> dict:
    """Add (or replace) a ``ClothChain``.  ``joints``: ModelDoc joint dicts, parents first: ``joint_name``,
    ``joint_parent`` (all but the first), ``simulate`` and the solver settings (``core.physics.joint_params``)."""
    if not joints:
        raise ValueError("cloth chain %r has no joints" % name)
    kids = _physics_folder(doc)
    kids[:] = [c for c in kids if not (c.get("_class") == "ClothChain" and c.get("name") == name)]
    chain = {"joints": [dict(j) for j in joints]}
    attrs = _chain_attrs(doc)
    if attrs is not None:
        chain["attrs"] = attrs
    chain["selection"] = []
    chain["version"] = 2
    node = {"_class": "ClothChain", "name": name, "root_bone": joints[0]["joint_name"], "chain": chain}
    kids.append(node)
    return node


WIND = "source2_tools_wind"


def add_wind(doc: Document, mph: float) -> None:
    """A wind that blows across the map, on all the hero's cloth, from the moment the hero appears."""
    kids = _physics_folder(doc)
    kids[:] = [c for c in kids if c.get("name") != WIND]
    kids.append({"_class": "ClothEffectWind", "name": WIND, "wind_speed_mph": float(mph), "time_multiplier": 1.0,
                 "angles": [0.0, 180.0, 0.0], "cloth_air_density": 1.0, "vortex_choppiness": 2.0, "vortex_count": 3,
                 "vortex_max_speed_mph": float(mph) * 0.5, "vortex_cell_size": 64.0})
    data = find_list(doc, "GameDataList")
    if data is None:
        data = {"_class": "GameDataList", "children": []}
        _root_children(doc).append(data)
    # the game starts the effect named here by itself
    data["children"][:] = [c for c in data["children"] if c.get("game_class") != "cloth_auto_effect"]
    data["children"].append({"_class": "GenericGameData", "name": "", "game_class": "cloth_auto_effect",
                             "game_keys": {"name": WIND}})


def remove_cloth_capsules(doc: Document) -> int:
    """Remove every cloth collision shape that was not added by this module.  Returns how many."""
    sb = softbody(doc, create=False)
    if sb is None:
        return 0
    before = len(sb["children"])
    sb["children"][:] = [c for c in sb["children"]
                         if not (isinstance(c, dict) and str(c.get("_class", "")).startswith("ClothShape"))]
    return before - len(sb["children"])


def add_cloth_capsule(doc: Document, name: str, bone: str, point0, point1, radius0: float,
                      radius1: Optional[float] = None, layers=(True,) * 4) -> dict:
    """Add (or replace) a capsule the cloth collides with.  Points are in ``bone``'s local space (inches)."""
    kids = _physics_folder(doc)
    # Stock capsules may live directly under Softbody or in another folder.
    for parent in kv3.walk(softbody(doc)):
        children = parent.get("children")
        if children is not None:
            children[:] = [c for c in children if not (c.get("_class") == "ClothShapeCapsule"
                                                       and c.get("name") == name)]
    node = {
        "_class": "ClothShapeCapsule", "name": name, "parent_bone": bone,
        **{"cloth_collision_layer%d" % k: bool(on) for k, on in enumerate(layers)},
        "cloth_collision_priority": 0, "vertex_map": "",
        "inverted_collision": False, "planarize": False, "bounciness": 0.0,
        "radius0": float(radius0), "radius1": float(radius0 if radius1 is None else radius1),
        "point0": [float(c) for c in point0], "point1": [float(c) for c in point1],
    }
    kids.append(node)
    return node


def add_jiggle_bone(doc: Document, bone: str, params: Optional[dict] = None, name: Optional[str] = None) -> dict:
    """Add (or replace) a ``JiggleBone`` on ``bone`` (settings: ``core.physics.jiggle_params``)."""
    lst = find_list(doc, "JiggleBoneList")
    if lst is None:
        lst = {"_class": "JiggleBoneList", "children": []}
        _root_children(doc).append(lst)
    lst["children"][:] = [c for c in lst["children"] if c.get("jiggle_root_bone") != bone]
    node = {"_class": "JiggleBone", "name": name or bone, "jiggle_root_bone": bone}
    node.update(params or {})
    lst["children"].append(node)
    return node


def list_physics(doc: Document) -> Dict[str, List[str]]:
    """``{"chains": [...], "jiggle": [...], "capsules": [...]}`` added by this module."""
    out = {"chains": [], "jiggle": [], "capsules": []}
    sb = softbody(doc, create=False)
    for c in (sb["children"] if sb else []):
        if isinstance(c, dict) and c.get("_class") == "Folder" and c.get("name") == PHYSICS_FOLDER:
            for n in c["children"]:
                key = {"ClothChain": "chains", "ClothShapeCapsule": "capsules"}.get(n.get("_class"))
                if key:
                    out[key].append(n.get("name", ""))
    lst = find_list(doc, "JiggleBoneList")
    out["jiggle"] = [c.get("jiggle_root_bone", "") for c in (lst["children"] if lst else [])]
    return out


# --------------------------------------------------------------------------- inspection helpers
# --------------------------------------------------------------------------- parts the game shows and hides
def body_groups(doc: Document) -> List[Tuple[str, List[str]]]:
    """``[(group, [choices])]`` of the model's parts the game switches between; groups with one choice are left out."""
    lst = find_list(doc, "BodyGroupList")
    out = []
    for g in lst["children"] if lst else []:
        names = [c.get("name", "") for c in g.get("children", []) if c.get("_class") == "BodyGroupChoice"]
        if len(names) > 1:
            out.append((g.get("name", ""), names))
    return out


def add_part(doc: Document, name: str, filename: str, group: str, choices: Iterable[str]) -> None:
    """Add a render mesh that only shows with the ``choices`` of the body group ``group``."""
    _mesh_nodes(doc).append({"_class": "RenderMeshFile", "name": name, "filename": filename.replace("\\", "/")})
    lst = find_list(doc, "BodyGroupList")
    for g in lst["children"] if lst else []:
        if g.get("name") == group:
            for c in g.get("children", []):
                if c.get("name") in set(choices):
                    c.setdefault("meshes", []).append(name)
    lods = find_list(doc, "LODGroupList")
    for lod in lods["children"] if lods else []:
        if lod.get("_class") == "LODGroup":
            lod.setdefault("mesh_references", []).append({"mesh_name": name})


def mesh_files(doc: Document) -> List[str]:
    """Unique DMX files referenced by render meshes, in order."""
    seen, out = set(), []
    for _n, f in list_render_meshes(doc):
        if f and f not in seen:
            seen.add(f)
            out.append(f)
    return out


def referenced_files(doc: Document) -> List[str]:
    """Every ``filename`` / ``source_filename`` style path in the document (dmx, vnmskel, ...)."""
    out = []
    for n in kv3.walk(doc):
        for k in ("filename", "source_filename"):
            v = n.get(k)
            if isinstance(v, str) and v:
                out.append(v)
    return out
