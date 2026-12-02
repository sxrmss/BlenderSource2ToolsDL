"""Source2Viewer-CLI wrapper: decompile hero models, extract + decompile hero materials.

Workspace layout produced (content-relative, identical to a CS2 addon content folder)::

    <out_dir>/models/heroes_wip/necro/necro.vmdl
    <out_dir>/models/heroes_wip/necro/*.dmx            meshes
    <out_dir>/models/heroes_wip/necro/clips/*.dmx      animations
    <out_dir>/models/heroes_wip/necro/materials/*.vmat + *.png     (decompile_materials)
"""
from __future__ import annotations

import os
import re
from typing import Dict, Iterable, List, Optional

from ..formats import vpk
from . import paths
from ._run import ToolError, run_tool

__all__ = ["decompile_hero_model", "extract_hero_materials", "decompile_materials",
           "list_hero_material_paths", "read_vmat_textures", "extract_files", "ToolError"]


def find_hero_vmdl(hero_dir, code):
    """Locate a decompiled hero even when the asset folder differs from its codename."""
    matches = []
    for folder, _, files in os.walk(os.path.join(hero_dir, "models")):
        canonical = os.path.basename(folder).casefold() == code.casefold()
        for name in files:
            low = name.casefold()
            if low == code.casefold() + ".vmdl":
                matches.append((0 if canonical else 1, os.path.join(folder, name)))
            elif canonical and low.startswith(code.casefold() + "_") and low.endswith(".vmdl") and "_lod" not in low:
                matches.append((2, os.path.join(folder, name)))
    return min(matches)[1] if matches else ""


def _norm_model(model_path: str, ext: str = "vmdl_c") -> str:
    p = model_path.replace("\\", "/").lstrip("/")
    for e in (".vmdl_c", ".vmdl"):
        if p.endswith(e):
            p = p[:-len(e)]
    return p + "." + ext


def _s2v(s2v: Optional[str]) -> str:
    exe = s2v or paths.find_source2viewer()
    if not exe or not os.path.isfile(exe):
        raise ToolError("Source2Viewer-CLI.exe not found (set the path in Source2 settings).")
    return exe


def _ensure(d: str) -> str:
    if not os.path.isdir(d):
        os.makedirs(d)
    return d


def decompile_hero_model(deadlock_root: str, model_path: str, out_dir: str,
                         s2v: Optional[str] = None, skip_softbody: bool = False,
                         timeout: float = 900) -> str:
    """Decompile ``models/.../<hero>.vmdl_c`` (+ DMX meshes and animation clips) into ``out_dir``.

    Returns the path of the written ``.vmdl``.  Raises :class:`ToolError` on failure.
    """
    exe = _s2v(s2v)
    vpath = _norm_model(model_path)
    pak = paths.deadlock_pak01(deadlock_root)
    if not os.path.isfile(pak):
        raise ToolError("Deadlock pak01_dir.vpk not found: " + pak)
    _ensure(out_dir)
    cmd = [exe, "-i", pak, "-f", vpath, "-d", "-o", out_dir]
    if skip_softbody:
        cmd.append("--skip_softbody_reconstruction")
    # cwd = out_dir: S2V drops exceptions.txt into its cwd
    _rc, out = run_tool(cmd, cwd=out_dir, timeout=timeout)
    vmdl = os.path.join(out_dir, *_norm_model(model_path, "vmdl").split("/"))
    if not os.path.isfile(vmdl):
        raise ToolError("Decompile produced no .vmdl (%s).\n%s" % (vmdl, "\n".join(out.strip().splitlines()[-10:])), out)
    return vmdl


def extract_files(deadlock_root: str, vpaths: Iterable[str], out_dir: str) -> List[str]:
    """Copy raw files out of Deadlock's pak01 (no decompile).  Missing files are skipped."""
    r = vpk.VpkReader(paths.deadlock_pak01(deadlock_root))
    written = []
    for p in vpaths:
        p = p.replace("\\", "/")
        if p in r:
            written.append(r.extract(p, out_dir))
    return written


def list_hero_material_paths(deadlock_root: str, model_path: str, reader: Optional[vpk.VpkReader] = None) -> List[str]:
    """All ``*.vmat_c`` below the hero's model folder (e.g. models/heroes_wip/necro/**)."""
    r = reader or vpk.VpkReader(paths.deadlock_pak01(deadlock_root))
    folder = _norm_model(model_path).rsplit("/", 1)[0] + "/"
    return [p for p in r.list(folder) if p.endswith(".vmat_c")]


def extract_hero_materials(deadlock_root: str, model_path: str, out_dir: str,
                           extra: Optional[Iterable[str]] = None) -> List[str]:
    """Extract the hero's compiled ``.vmat_c`` files (needed as compile stubs) into ``out_dir``."""
    r = vpk.VpkReader(paths.deadlock_pak01(deadlock_root))
    todo = list_hero_material_paths(deadlock_root, model_path, r)
    todo += [e for e in (extra or []) if e.endswith(".vmat_c") and e in r]
    return [r.extract(p, out_dir) for p in dict.fromkeys(todo)]


def decompile_materials(deadlock_root: str, vmat_paths: Iterable[str], out_dir: str,
                        s2v: Optional[str] = None, timeout: float = 900) -> List[str]:
    """Decompile materials to ``.vmat`` text + referenced textures as PNG (for previews in Maya).

    ``vmat_paths`` are game paths ("models/heroes_wip/necro/materials/necro_upper.vmat_c" or a
    folder prefix such as "models/heroes_wip/necro/materials/").  Returns the written ``.vmat`` files.
    """
    exe = _s2v(s2v)
    flt = ",".join(p.replace("\\", "/") for p in vmat_paths)
    if not flt:
        return []
    _ensure(out_dir)
    cmd = [exe, "-i", paths.deadlock_pak01(deadlock_root), "-f", flt, "-e", "vmat_c", "-d", "-o", out_dir]
    run_tool(cmd, cwd=out_dir, timeout=timeout)
    found = []
    for dp, _dn, fns in os.walk(out_dir):
        for fn in fns:
            if fn.endswith(".vmat"):
                found.append(os.path.join(dp, fn))
    return sorted(found)


_VMAT_TEX = re.compile(r'^\s*"(Texture[A-Za-z0-9_]*)"\s+"([^"]+)"', re.M)


def read_vmat_textures(vmat_file: str) -> Dict[str, str]:
    """``{param: texture path}`` from a decompiled .vmat (e.g. TextureColor1 -> models/.../x.png)."""
    with open(vmat_file, "r", encoding="utf-8", errors="replace") as f:
        return dict(_VMAT_TEX.findall(f.read()))
