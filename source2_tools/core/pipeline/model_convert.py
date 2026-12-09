"""Compiled Source 2 models (a loose ``.vmdl_c`` or one inside a ``.vpk`` mod) to glTF via Source2Viewer-CLI.

Source2Viewer only resolves a model's materials and textures from the package it reads, so the model goes into
a temporary VPK and every file Source2Viewer reports as missing (``Failed to load "..."``) is added from the
model's own folder tree or VPK, else from Deadlock's pak01, until nothing more can be found::

    list_vpk_models("pak05_dir.vpk")                    -> ["models/heroes_staging/hornet_v3/hornet.vmdl_c"]
    to_glb("pak05_dir.vpk", out_dir, model=...)         -> ".../hornet.glb" (textures as PNG next to it)
    to_glb("C:/x/game/models/a/b.vmdl_c", out_dir)      -> ".../b.glb"
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from typing import List, Optional, Tuple

from ..formats import vpk
from . import paths
from ._run import ToolError, run_tool

__all__ = ["MODEL_EXTS", "list_vpk_models", "loose_root", "to_glb", "ToolError"]

MODEL_EXTS = (".vmdl_c", ".vpk")
_MISSING = re.compile(r'Failed to load "([^"]+)"')


def list_vpk_models(vpk_path: str) -> List[str]:
    """Game paths of the ``.vmdl_c`` files in a VPK, sorted."""
    return sorted(p for p in vpk.VpkReader(vpk_path).list() if p.endswith(".vmdl_c"))


def loose_root(path: str) -> Tuple[str, str]:
    """``(folder the game paths start in, game path of the file)``: the last ``models`` folder on the path marks
    the root; without one the file's own folder is the root."""
    parts = os.path.abspath(path).replace("\\", "/").split("/")
    low = [p.lower() for p in parts]
    if "models" in low[:-1]:
        i = max(j for j, p in enumerate(low[:-1]) if p == "models")
        return "/".join(parts[:i]), "/".join(parts[i:]).lower()
    return "/".join(parts[:-1]), parts[-1].lower()


def to_glb(src: str, out_dir: str, model: Optional[str] = None, deadlock_root: Optional[str] = None,
           s2v: Optional[str] = None, timeout: float = 600, max_rounds: int = 6) -> str:
    """Convert ``src`` (``.vmdl_c`` or ``.vpk``; ``model`` picks the model inside a VPK that holds several) to
    a ``.glb`` with materials in ``out_dir``.  Returns the ``.glb`` path."""
    st = paths.Settings()
    exe = s2v or st.source2viewer()
    if not exe or not os.path.isfile(exe):
        raise ToolError("Source2Viewer-CLI.exe not found (set the path in Source2 settings).")
    sources = []
    if src.lower().endswith(".vpk"):
        r = vpk.VpkReader(src)
        models = sorted(p for p in r.list() if p.endswith(".vmdl_c"))
        if model is None:
            if len(models) != 1:
                raise ToolError("%s holds %d models; pick one." % (os.path.basename(src), len(models)))
            model = models[0]
        model = model.replace("\\", "/").lower()
        if model not in r:
            raise ToolError("%s is not in %s." % (model, os.path.basename(src)))
        sources.append(lambda p, r=r: r.read(p) if p in r else None)
    else:
        root, model = loose_root(src)
        sources.append(lambda p: os.path.join(root, *p.split("/"))
                       if os.path.isfile(os.path.join(root, *p.split("/"))) else None)
    dl = deadlock_root or st.deadlock_root()
    if dl and os.path.isfile(paths.deadlock_pak01(dl)):
        game = vpk.VpkReader(paths.deadlock_pak01(dl))
        sources.append(lambda p: game.read(p) if p in game else None)

    def find(p):
        for s in sources:
            data = s(p)
            if data is not None:
                return data
        return None

    files = {model: find(model) if src.lower().endswith(".vpk") else src}
    stem = os.path.splitext(os.path.basename(model))[0]
    os.makedirs(out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="s2model_")
    try:
        pak = os.path.join(tmp, "model_dir.vpk")
        for _round in range(max_rounds):
            vpk.write_vpk(pak, files)
            _rc, text = run_tool([exe, "-i", pak, "-f", model, "--gltf_export_format", "glb",
                                  "--gltf_export_materials", "-o", out_dir], cwd=tmp, timeout=timeout)
            added = 0
            for p in dict.fromkeys(m.replace("\\", "/").lower() for m in _MISSING.findall(text)):
                if p not in files:
                    data = find(p)
                    if data is not None:
                        files[p] = data
                        added += 1
            if not added:
                break
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    glb = os.path.join(out_dir, *(model[:-len(".vmdl_c")] + ".glb").split("/"))
    if not os.path.isfile(glb):
        raise ToolError("Source2Viewer wrote no glTF for %s.\n%s" % (model, text[-600:]), text)
    return glb
