"""Stage a workspace into a CS2 addon and compile it with CS2's ``resourcecompiler.exe``.

Only ever writes inside ``<CS2>/content/csgo_addons/dlblend_*`` and ``<CS2>/game/csgo_addons/dlblend_*``.

Layout::

    <CS2>/content/csgo_addons/<addon>/models/heroes_wip/necro/necro.vmdl + *.dmx   (sources)
    <CS2>/game/csgo_addons/<addon>/models/heroes_wip/necro/materials/*.vmat_c      (STUBS: copies of the
                                                                                    original Deadlock materials)
    <CS2>/game/csgo_addons/<addon>/shaders/vfx/pbr_pc_50_{features,ps,vs}.vcs      (Deadlock shader, only
                                                                                    when custom pbr materials are used)

Custom materials (``shader "pbr.vfx"``) compile with CS2's compiler once Deadlock's three pbr ``.vcs``
files are present in the addon's ``shaders/vfx`` folder and there is NO (empty) ``pbr.ini`` next to them.
"""
from __future__ import annotations

import os
import re
import shutil
import time
from typing import Dict, Iterable, List, Optional, Sequence, Set

from ..formats import vpk
from . import paths, vmdl as vmdl_mod
from ._run import ToolError, run_tool

ADDON_PREFIX = "dlblend_"
# a "WARNING:" summary is a successful compile that printed warnings
_SUMMARY = re.compile(r"(OK|WARNING|ERROR):\s*(\d+)\s+compiled,\s*(\d+)\s+failed(?:,\s*(\d+)\s+skipped)?")
_VMAT_REF = re.compile(rb"[A-Za-z0-9_\-./]+\.vmat\b")
_SHADER_KEY = re.compile(r'^\s*"shader"\s+"([^"]+)"', re.M)
_TEX_KEY = re.compile(r'^\s*"Texture[A-Za-z0-9_]*"\s+"([^"]+)"', re.M)
_SHADER_SUFFIXES = ("_pc_50_features.vcs", "_pc_50_ps.vcs", "_pc_50_vs.vcs", "_pc_50_psrs.vcs",
                    "_pc_50_gs.vcs", "_pc_50_hs.vcs", "_pc_50_ds.vcs", "_pc_50_cs.vcs")


class CompileError(ToolError):
    """Compilation failed; ``.result`` holds the :class:`CompileResult`."""

    result = None  # type: Optional["CompileResult"]


class CompileResult(object):
    def __init__(self):
        self.ok = False
        self.compiled = 0
        self.failed = 0
        self.skipped = 0
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.outputs: List[str] = []        # every *_c written during the run (absolute)
        self.log = ""
        self.missing_materials: List[str] = []   # referenced but not found in Deadlock (stubs impossible)
        self.stubs: List[str] = []               # absolute paths of stub vmat_c copies (NEVER ship)
        self.custom_outputs: List[str] = []      # compiled custom materials/textures (ship)
        self.vmdl_c: Optional[str] = None
        self.game_dir = ""
        self.content_dir = ""

    def __repr__(self):
        return "CompileResult(ok=%s, compiled=%d, failed=%d, errors=%d, outputs=%d)" % (
            self.ok, self.compiled, self.failed, len(self.errors), len(self.outputs))


# --------------------------------------------------------------------------- helpers
def check_addon_name(addon: str) -> str:
    if not addon.startswith(ADDON_PREFIX) or not re.match(r"^[A-Za-z0-9_]+$", addon):
        raise ValueError("addon name must match %s* (letters, digits, underscore): %r" % (ADDON_PREFIX, addon))
    return addon


def addon_dirs(cs2_root: str, addon: str):
    check_addon_name(addon)
    return paths.cs2_content_addon(cs2_root, addon), paths.cs2_game_addon(cs2_root, addon)


def _copy_if_changed(src: str, dst: str) -> None:
    d = os.path.dirname(dst)
    if not os.path.isdir(d):
        os.makedirs(d)
    if os.path.isfile(dst):
        a, b = os.stat(src), os.stat(dst)
        if a.st_size == b.st_size and int(a.st_mtime) <= int(b.st_mtime):
            return
    shutil.copyfile(src, dst)


def _rel(p: str) -> str:
    return p.replace("\\", "/").lstrip("/")


def find_material_refs(dmx_files: Iterable[str]) -> List[str]:
    """Material game paths (``models/.../x.vmat``) referenced by DMX files (binary or text)."""
    refs: Dict[str, None] = {}
    for f in dmx_files:
        try:
            with open(f, "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        for m in _VMAT_REF.findall(data):
            s = m.decode("ascii", "replace").lstrip("/")
            if "/" in s:
                refs[s] = None
    return list(refs)


def find_bad_material_refs(dmx_files: Iterable[str]) -> List[str]:
    """Material names inside exported DMX files that are NOT ``.vmat`` paths (e.g. ``lambert1`` or
    ``x.vmt``).  Those are fatal ("missing material") at compile time and invisible to
    :func:`find_material_refs`.  Returns ``["file.dmx: name", ...]``."""
    from ..formats import dmx_model
    bad: List[str] = []
    for f in dmx_files:
        try:
            sc = dmx_model.load_scene(f)
        except Exception as e:  # noqa: BLE001
            bad.append("%s: unreadable (%s)" % (os.path.basename(f), e))
            continue
        for m in sc.materials:
            ref = (m.path or m.name or "").replace("\\", "/")
            if not ref.lower().endswith(".vmat") or "/" not in ref:
                bad.append("%s: %s" % (os.path.basename(f), ref or "<empty>"))
    return bad


def _cs2_has_shader(cs2_root: str, shader: str) -> bool:
    name = shader[:-4] if shader.endswith(".vfx") else shader
    for sub in ("csgo", "core"):
        v = os.path.join(cs2_root, "game", sub, "shaders_pc_dir.vpk")
        if os.path.isfile(v):
            if "shaders/vfx/%s_pc_50_features.vcs" % name in vpk.VpkReader(v):
                return True
    return False


def provision_shader(cs2_root: str, deadlock_root: str, game_addon_dir: str, shader: str) -> List[str]:
    """Copy a Deadlock-only shader (e.g. ``pbr.vfx``) into the addon so CS2's compiler accepts materials using it.

    Copies ``<name>_pc_50_{features,ps,vs,...}.vcs`` from Deadlock's ``shaders_pc_dir.vpk`` (never the
    0-byte ``.ini``: its presence breaks shader lookup).  Returns written paths.
    """
    name = shader[:-4] if shader.endswith(".vfx") else shader
    r = vpk.VpkReader(paths.deadlock_shaders_vpk(deadlock_root))
    written = []
    for suf in _SHADER_SUFFIXES:
        vp = "shaders/vfx/%s%s" % (name, suf)
        if vp in r:
            dst = os.path.join(game_addon_dir, *vp.split("/"))
            if not (os.path.isfile(dst) and os.path.getsize(dst) == r.entries[vp].size):
                r.extract(vp, game_addon_dir)
            written.append(dst)
    if not written:
        raise CompileError("Shader %s not found in Deadlock shaders_pc_dir.vpk" % shader)
    # tolerated fallback shader used by pbr's depth modes (avoids a harmless warning)
    fb = "shaders/vfx/depth_only_bindless_pc_50_features.vcs"
    if fb in r and not _cs2_has_shader(cs2_root, "depth_only_bindless"):
        for suf in _SHADER_SUFFIXES:
            vp = "shaders/vfx/depth_only_bindless%s" % suf
            if vp in r:
                written.append(r.extract(vp, game_addon_dir))
    ini = os.path.join(game_addon_dir, "shaders", "vfx", name + ".ini")
    if os.path.isfile(ini) and os.path.getsize(ini) == 0:
        os.remove(ini)
    return written


def parse_output(text: str, res: CompileResult) -> None:
    res.log = text
    m = None
    for m in _SUMMARY.finditer(text):
        pass
    if m:
        res.compiled, res.failed = int(m.group(2)), int(m.group(3))
        res.skipped = int(m.group(4) or 0)
        res.ok = m.group(1) in ("OK", "WARNING") and res.failed == 0
    hits = []
    for line in text.splitlines():
        s = line.strip()
        if not s or _SUMMARY.search(s):
            continue
        low = s.lower()
        if "[fail]" in low or "error" in low or "warning" in low or "not found" in low \
                or "failed" in low or "missing" in low or "cannot" in low:
            hits.append(s)
    if res.failed or not m:
        res.errors = hits
    else:
        res.warnings = hits


# --------------------------------------------------------------------------- staging
def stage_workspace(cs2_root: str, addon: str, workspace_dir: str, vmdl_rel: str) -> Dict[str, str]:
    """Copy the model sources into the addon content folder.

    Copies the ``.vmdl`` and every DMX it references (meshes + animation clips) keeping content-relative
    paths.  Returns ``{"content_dir", "game_dir", "vmdl"}`` (``vmdl`` = absolute path of the staged file).
    """
    content, game = addon_dirs(cs2_root, addon)
    os.makedirs(content, exist_ok=True)
    os.makedirs(game, exist_ok=True)
    info = os.path.join(game, "addoninfo.txt")
    if not os.path.isfile(info):
        with open(info, "w") as f:
            f.write('"AddonInfo"\n{\n\t"IsTemplate"\t"0"\n\t"IsPlayable"\t"0"\n}\n')
    vmdl_rel = _rel(vmdl_rel)
    src_vmdl = os.path.join(workspace_dir, *vmdl_rel.split("/"))
    if not os.path.isfile(src_vmdl):
        raise CompileError("vmdl not found in workspace: " + src_vmdl)
    _copy_if_changed(src_vmdl, os.path.join(content, *vmdl_rel.split("/")))
    doc = vmdl_mod.load(src_vmdl)
    missing = []
    for ref in vmdl_mod.referenced_files(doc):
        ref = _rel(ref)
        src = os.path.join(workspace_dir, *ref.split("/"))
        if ref.lower().endswith((".dmx", ".fbx", ".smd")):
            if os.path.isfile(src):
                _copy_if_changed(src, os.path.join(content, *ref.split("/")))
            else:
                missing.append(ref)
    if missing:
        raise CompileError("Referenced files missing from workspace:\n  " + "\n  ".join(missing[:20]))
    return {"content_dir": content, "game_dir": game, "vmdl": os.path.join(content, *vmdl_rel.split("/"))}


def stage_material_stubs(deadlock_root: str, workspace_dir: str, vmdl_rel: str, game_dir: str,
                         skip: Iterable[str] = (), extra: Iterable[str] = ()) -> Dict[str, List[str]]:
    """Copy the original ``*.vmat_c`` of every material the meshes reference into the addon game folder.

    CS2 treats a missing material as fatal.  ``skip`` = material paths (``x.vmat``) we compile ourselves.
    Returns ``{"stubs": [...abs paths], "missing": [...vmat paths]}``.
    """
    doc = vmdl_mod.load(os.path.join(workspace_dir, *_rel(vmdl_rel).split("/")))
    dmx = [os.path.join(workspace_dir, *_rel(m).split("/")) for m in vmdl_mod.mesh_files(doc)]
    refs = find_material_refs(dmx) + [e for e in extra]
    skip_set = {_rel(s) for s in skip}
    reader = vpk.VpkReader(paths.deadlock_pak01(deadlock_root))
    stubs, missing = [], []
    for ref in dict.fromkeys(refs):
        if ref in skip_set:
            continue
        vp = ref + "_c"
        if vp in reader:
            dst = os.path.join(game_dir, *vp.split("/"))
            if not os.path.isfile(dst):
                reader.extract(vp, game_dir)
            stubs.append(dst)
        else:
            missing.append(ref)
    return {"stubs": stubs, "missing": missing}


def stage_custom_materials(workspace_dir: str, content_dir: str, vmats: Iterable[str]) -> List[str]:
    """Copy custom ``.vmat`` files and the textures they reference into the content folder.

    ``vmats`` are content-relative paths (``models/heroes_wip/necro/materials/necro_upper.vmat``).
    Returns the list of staged vmat game paths.
    """
    staged = []
    for v in vmats:
        v = _rel(v)
        src = os.path.join(workspace_dir, *v.split("/"))
        if not os.path.isfile(src):
            raise CompileError("custom material not found: " + src)
        _copy_if_changed(src, os.path.join(content_dir, *v.split("/")))
        with open(src, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        for tex in _TEX_KEY.findall(text):
            tex = _rel(tex)
            tsrc = os.path.join(workspace_dir, *tex.split("/"))
            if os.path.isfile(tsrc):
                _copy_if_changed(tsrc, os.path.join(content_dir, *tex.split("/")))
        staged.append(v)
    return staged


def _custom_shaders(content_dir: str, vmats: Iterable[str]) -> Set[str]:
    out = set()
    for v in vmats:
        with open(os.path.join(content_dir, *_rel(v).split("/")), "r", encoding="utf-8", errors="replace") as f:
            m = _SHADER_KEY.search(f.read())
        if m:
            out.add(m.group(1))
    return out


def collect_material_outputs(game_dir: str, vmat_c_files: Iterable[str]) -> List[str]:
    """Compiled custom materials + the ``.vtex_c`` textures they reference (found via the vmat_c's
    resource reference table), whether or not they were rebuilt in this run."""
    out: List[str] = []
    for vc in vmat_c_files:
        out.append(vc)
        with open(vc, "rb") as f:
            data = f.read()
        for m in re.findall(rb"[A-Za-z0-9_\-./]+\.vtex", data):
            p = os.path.join(game_dir, *(m.decode("ascii") + "_c").split("/"))
            if os.path.isfile(p) and p not in out:
                out.append(p)
    return out


# --------------------------------------------------------------------------- compile
def run_resourcecompiler(cs2_root: str, input_file: str, timeout: float = 1800) -> str:
    rc = paths.resourcecompiler(cs2_root)
    if not os.path.isfile(rc):
        raise CompileError("resourcecompiler.exe not found: " + rc)
    # cwd = bin dir (rc loads its DLLs relative to it).  Non-zero exit codes are possible on failure,
    # the text summary is authoritative -> check=False.
    _code, text = run_tool([rc, "-nop4", "-fshallow", "-i", input_file], cwd=os.path.dirname(rc),
                           timeout=timeout, check=False)
    return text


def compile_model(deadlock_root: str, cs2_root: str, workspace_dir: str, vmdl_rel: str,
                  addon: str = "dlblend_work", custom_materials: Sequence[str] = (),
                  material_dir: Optional[str] = None, raise_on_error: bool = True,
                  check_meshes: Sequence[str] = ()) -> CompileResult:
    """Stage ``workspace_dir`` + material stubs into the CS2 addon, compile, and collect results.

    ``vmdl_rel``: content-relative path of the model, e.g. ``models/heroes_wip/necro/necro.vmdl``.
    ``custom_materials``: content-relative ``.vmat`` paths in the workspace that must be compiled
    (they replace the stub of the same path; their ``.vtex_c`` textures are produced too).
    ``material_dir``: folder holding those vmats/textures when different from ``workspace_dir``.
    ``check_meshes``: content-relative DMX files (our exports) whose material names must all be ``.vmat``
    paths; otherwise the compile is refused with a clear error.
    """
    res = CompileResult()
    bad = find_bad_material_refs([os.path.join(workspace_dir, *_rel(m).split("/")) for m in check_meshes])
    if bad:
        res.errors += ["exported mesh references materials that are not .vmat paths: " + b for b in bad]
        res.ok = False
        if raise_on_error:
            raise CompileError("; ".join(res.errors), "")
        return res
    st = stage_workspace(cs2_root, addon, workspace_dir, vmdl_rel)
    res.content_dir, res.game_dir = st["content_dir"], st["game_dir"]
    customs = stage_custom_materials(material_dir or workspace_dir, res.content_dir, custom_materials)
    mats = stage_material_stubs(deadlock_root, workspace_dir, vmdl_rel, res.game_dir, skip=customs)
    res.stubs, res.missing_materials = mats["stubs"], mats["missing"]
    if res.missing_materials:
        res.warnings.append("materials not found in Deadlock (compile may fail): " + ", ".join(res.missing_materials))

    for shader in _custom_shaders(res.content_dir, customs):
        if not _cs2_has_shader(cs2_root, shader):
            provision_shader(cs2_root, deadlock_root, res.game_dir, shader)

    start = time.time() - 1.0
    texts = []
    sub = CompileResult()
    for vm in customs:
        texts.append(run_resourcecompiler(cs2_root, os.path.join(res.content_dir, *vm.split("/"))))
    texts.append(run_resourcecompiler(cs2_root, st["vmdl"]))
    full = "\n".join(texts)
    parse_output(texts[-1], sub)
    res.compiled, res.failed, res.skipped = sub.compiled, sub.failed, sub.skipped
    res.ok, res.errors = sub.ok, sub.errors
    res.warnings += sub.warnings
    # earlier (material) invocations
    for t in texts[:-1]:
        mres = CompileResult()
        parse_output(t, mres)
        res.compiled += mres.compiled
        res.failed += mres.failed
        res.skipped += mres.skipped
        res.ok = res.ok and mres.ok
        res.errors += mres.errors
        res.warnings += mres.warnings
    res.log = full

    for dp, _dn, fns in os.walk(res.game_dir):
        for fn in fns:
            if fn.endswith("_c"):
                p = os.path.join(dp, fn)
                if os.path.getmtime(p) >= start:
                    res.outputs.append(p)
    res.outputs.sort()
    vm_c = os.path.join(res.game_dir, *(_rel(vmdl_rel) + "_c").split("/"))
    if os.path.isfile(vm_c) and (os.path.getmtime(vm_c) >= start or (res.ok and res.failed == 0)):
        res.vmdl_c = vm_c
    cust_c = [os.path.join(res.game_dir, *(_rel(cm) + "_c").split("/")) for cm in customs]
    res.custom_outputs = collect_material_outputs(res.game_dir, [p for p in cust_c if os.path.isfile(p)])
    cust_prefix = set(os.path.normcase(p) for p in cust_c)
    if customs:
        res.ok = res.ok and all(os.path.isfile(c) for c in cust_prefix)
    if not res.vmdl_c or not res.ok:
        res.ok = False
        if raise_on_error:
            err = CompileError("resourcecompiler failed (%d failed).\n%s" % (
                res.failed, "\n".join(res.errors[-15:]) or full[-1500:]), full)
            err.result = res
            raise err
    return res
