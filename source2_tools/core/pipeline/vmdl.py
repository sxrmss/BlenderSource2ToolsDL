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


# --------------------------------------------------------------------------- inspection helpers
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
