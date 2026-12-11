"""Hero animation clips from Deadlock via Source2Viewer-CLI (glTF export), cached in the hero workspace.

Deadlock heroes animate with NM clips (``models/heroes_wip/<hero>/clips/*.vnmclip_c``, ~250-300 per hero) plus
a few DMX ``AnimFile`` animations listed in the hero's vmdl.  Source2Viewer's glTF export contains BOTH under
these names (verified on ``necro``)::

    NM clip   "models/heroes_wip/necro/clips/<stem>"        (exported with ``--gltf_animation_list <stem>``)
    DMX anim  "<anim name from the vmdl AnimationList>"

Exporting a single clip without meshes (``--gltf_mesh_list <nonexistent>``) takes ~0.4 s and ~330 KB, the
whole set ~6 s / 100 MB, so clips are exported on demand and cached as ``<workspace>/<codename>/anims/<name>.glb``.
Listing clips needs no export at all (VPK directory, ~0.2 s).

    clips = list_clips("necro", workspace_root)           -> [ClipInfo]
    export_clips("necro", ["run_n"], workspace_root)      -> {name: glb path}
    load_clip("necro", "weapon_run_n", workspace_root)    -> formats.gltf.NamedAnimation (Source space)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from typing import Callable, Dict, Iterable, List, Optional

from . import paths
from .decompile import find_hero_vmdl
from ._run import ToolError, run_tool

__all__ = ["ClipInfo", "anims_dir", "list_clips", "export_clips", "load_clip", "clip_cache_path", "probe_clips",
           "clips_probed", "unplayable_clips", "mark_unplayable", "UnplayableClip", "ToolError"]


class UnplayableClip(ToolError):
    """The clip has no bone animation Source2Viewer can export; it is hidden from later listings."""


class ClipInfo(object):
    """One animation clip.  ``name`` is unique (DMX anims are prefixed ``dmx/``), ``export_name`` is the name
    handed to ``--gltf_animation_list`` and ``gltf_name`` the animation name inside the exported glTF."""
    __slots__ = ("name", "kind", "export_name", "gltf_name")

    def __init__(self, name, kind, export_name, gltf_name):
        self.name, self.kind, self.export_name, self.gltf_name = name, kind, export_name, gltf_name

    def to_dict(self):
        return {k: getattr(self, k) for k in self.__slots__}

    def __repr__(self):
        return "ClipInfo(%s, %s)" % (self.name, self.kind)


def _code(codename):
    c = (codename or "").strip()
    return c[5:] if c.lower().startswith("hero_") else c


def anims_dir(codename, workspace_root):
    return os.path.join(workspace_root, _code(codename), "anims")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def clip_cache_path(codename, clip_name, workspace_root):
    # Earlier exports contain raw additive deltas and cannot be played as local poses.
    return os.path.join(anims_dir(codename, workspace_root), "composed", _safe(clip_name) + ".glb")


def _decompiled_vmdl(code, workspace_root):
    return find_hero_vmdl(os.path.join(workspace_root, code, "decompiled"), code)


def model_path(codename, workspace_root, deadlock_root=None):
    """Game path of the hero model (``models/heroes_wip/necro/necro.vmdl_c``)."""
    code = _code(codename)
    v = _decompiled_vmdl(code, workspace_root)
    if v:
        rel = os.path.relpath(v, os.path.join(workspace_root, code, "decompiled")).replace("\\", "/")
        return rel[:-5] + ".vmdl_c"
    dl = deadlock_root or paths.Settings().deadlock_root()
    if dl:
        try:
            from . import heroes
            h = heroes.find_hero(heroes.list_heroes(dl, include_unreleased=True), code)
            if h:
                return h.model_path
        except Exception:  # noqa: BLE001
            pass
    return "models/heroes_wip/%s/%s.vmdl_c" % (code, code)


_ANIMFILE = re.compile(r'_class\s*=\s*"AnimFile"\s*name\s*=\s*"([^"]+)"')


def _dmx_anim_names(code, workspace_root):
    v = _decompiled_vmdl(code, workspace_root)
    if not v:
        return []
    try:
        with open(v, "r", encoding="utf-8", errors="replace") as f:
            return list(dict.fromkeys(_ANIMFILE.findall(f.read())))
    except OSError:
        return []


def _unplayable_file(code, workspace_root):
    return os.path.join(anims_dir(code, workspace_root), "unplayable.json")


def _read_unplayable(code, workspace_root):
    try:
        with open(_unplayable_file(code, workspace_root), "r", encoding="utf-8") as f:
            data = json.load(f)
        return bool(data.get("probed")), set(data.get("clips", []))
    except (OSError, ValueError, TypeError, AttributeError):
        return False, set()


def _write_unplayable(code, workspace_root, probed, names):
    os.makedirs(anims_dir(code, workspace_root), exist_ok=True)
    with open(_unplayable_file(code, workspace_root), "w", encoding="utf-8") as f:
        json.dump({"probed": bool(probed), "clips": sorted(names)}, f)


def unplayable_clips(codename, workspace_root):
    """Names of the hero's clips known to have no exportable bone animation."""
    return _read_unplayable(_code(codename), workspace_root)[1]


def clips_probed(codename, workspace_root):
    """Whether :func:`probe_clips` has classified this hero's clips."""
    return _read_unplayable(_code(codename), workspace_root)[0]


def mark_unplayable(codename, names, workspace_root):
    code = _code(codename)
    probed, known = _read_unplayable(code, workspace_root)
    _write_unplayable(code, workspace_root, probed, known | set(names))


def list_clips(codename, workspace_root, deadlock_root=None, refresh=False) -> List[ClipInfo]:
    """All playable clips of a hero, sorted by name.  Cached in ``<workspace>/<code>/anims/clips.json``; the pak
    is only read when there is no cache (or ``refresh``).  Clips in ``unplayable.json`` are left out."""
    code = _code(codename)
    hidden = unplayable_clips(code, workspace_root)
    return [c for c in _all_clips(code, workspace_root, deadlock_root, refresh) if c.name not in hidden]


def _all_clips(code, workspace_root, deadlock_root=None, refresh=False) -> List[ClipInfo]:
    d = anims_dir(code, workspace_root)
    cache = os.path.join(d, "clips.json")
    if not refresh and os.path.isfile(cache):
        try:
            with open(cache, "r", encoding="utf-8") as f:
                return [ClipInfo(**c) for c in json.load(f)
                        if not (c["kind"] == "nm" and ".vnmclip+" in c["name"])]
        except (OSError, ValueError, TypeError):
            pass
    dl = deadlock_root or paths.Settings().deadlock_root()
    mp = model_path(code, workspace_root, dl)
    folder = mp.rsplit("/", 1)[0] + "/clips/"
    clips: List[ClipInfo] = []
    if dl and os.path.isfile(paths.deadlock_pak01(dl)):
        from ..formats import vpk
        r = vpk.VpkReader(paths.deadlock_pak01(dl))
        for p in r.list(folder):
            if p.endswith(".vnmclip_c") and "/" not in p[len(folder):] and ".vnmclip+" not in p:
                stem = p[len(folder):-len(".vnmclip_c")]
                clips.append(ClipInfo(stem, "nm", stem, folder + stem))
    for n in _dmx_anim_names(code, workspace_root):
        clips.append(ClipInfo("dmx/" + n, "dmx", n, n))
    clips.sort(key=lambda c: c.name.lower())
    if clips:
        try:
            os.makedirs(d, exist_ok=True)
            with open(cache, "w", encoding="utf-8") as f:
                json.dump([c.to_dict() for c in clips], f)
        except OSError:
            pass
    return clips


def _find_clip(codename, name, workspace_root, deadlock_root=None):
    clips = list_clips(codename, workspace_root, deadlock_root)
    return next((c for c in clips if c.name == name), None) or next((c for c in clips if c.export_name == name), None)


def export_clips(codename, names: Iterable[str], workspace_root, deadlock_root=None, s2v=None,
                 progress: Optional[Callable] = None, force=False, timeout=300) -> Dict[str, str]:
    """Export the clips ``names`` (``ClipInfo.name``) to cached ``.glb`` files; returns ``{name: path}``.

    One Source2Viewer call per missing clip (mesh-less, every key frame kept).  Raises :class:`ToolError` when a
    clip cannot be exported (e.g. ``ui_hero_reveal`` is rejected by the game's exporter).
    """
    code = _code(codename)
    st = paths.Settings()
    dl = deadlock_root or st.deadlock_root()
    if not dl:
        raise ToolError("Deadlock folder not found (Setup tab).")
    exe = s2v or st.source2viewer()
    names = list(names)
    mp = model_path(code, workspace_root, dl)
    d = anims_dir(code, workspace_root)
    os.makedirs(d, exist_ok=True)
    out: Dict[str, str] = {}
    for i, nm in enumerate(names):
        info = _find_clip(code, nm, workspace_root, dl)
        if info is None:
            raise ToolError("Unknown clip %r for %s" % (nm, code))
        target = clip_cache_path(code, info.name, workspace_root)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.isfile(target) and not force:
            out[info.name] = target
            continue
        if progress:
            progress(i / float(max(1, len(names))), "Exporting clip %s (%d/%d)" % (info.name, i + 1, len(names)))
        if not exe or not os.path.isfile(exe):
            raise ToolError("Source2Viewer-CLI.exe not found (set the path in Source2 settings).")
        tmp = tempfile.mkdtemp(prefix="s2anim_")
        try:
            cmd = [exe, "-i", paths.deadlock_pak01(dl), "-f", mp, "--gltf_export_format", "glb",
                   "--gltf_animation_list", info.export_name, "--gltf_keep_all_keyframes", "--gltf_compose_additive",
                   "--gltf_mesh_list", "none_", "-q", "-o", tmp]
            _rc, text = run_tool(cmd, cwd=tmp, timeout=timeout)
            glb = ""
            for dp, _dn, fns in os.walk(tmp):
                for fn in fns:
                    if fn.endswith(".glb") and not fn.endswith("_physics.glb"):
                        glb = os.path.join(dp, fn)
            if not glb:
                mark_unplayable(code, [info.name], workspace_root)
                raise UnplayableClip("Source2Viewer exported no glTF for clip %s.\n%s" % (info.name, text[-600:]),
                                     text)
            shutil.move(glb, target)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        out[info.name] = target
    if progress:
        progress(1.0, "Clips ready")
    return out


def load_clip(codename, name, workspace_root, deadlock_root=None, s2v=None, progress=None, fps=30.0):
    """Export if needed, then read the clip as a ``formats.gltf.NamedAnimation`` (Source space, local)."""
    from ..formats import gltf
    info = _find_clip(codename, name, workspace_root, deadlock_root)
    if info is None:
        raise ToolError("Unknown clip %r" % name)
    path = export_clips(codename, [info.name], workspace_root, deadlock_root, s2v, progress)[info.name]
    g = gltf.Gltf.load(path)
    if info.gltf_name not in playable_animations(g):
        mark_unplayable(codename, [info.name], workspace_root)
        raise UnplayableClip("Clip %s can't be previewed: it has no bone animation that Source2Viewer can export "
                             "(some ability / event clips only drive effects or other clips). Try another clip."
                             % info.name)
    anim = gltf.load_animations(g, names=[info.gltf_name], fps=fps)[0]
    anim.name = info.name
    return anim


def playable_animations(g):
    """Names of the animations in a ``formats.gltf.Gltf`` that move at least one bone."""
    from ..formats import gltf
    _bones, n2b, _parents = gltf._bone_layout(g)
    out = set()
    for i, a in enumerate(g.js.get("animations", [])):
        if any(ch.get("target", {}).get("node") in n2b and ch.get("target", {}).get("path") in ("translation",
                                                                                                "rotation")
               for ch in a.get("channels", [])):
            out.add(a.get("name", "animation_%d" % i))
    return out


def probe_clips(codename, workspace_root, deadlock_root=None, s2v=None, progress=None, timeout=900):
    """Export every clip of the hero in one Source2Viewer call (~6 s, nothing kept) and record the ones without
    bone animation as unplayable.  Returns their names."""
    from ..formats import gltf
    code = _code(codename)
    st = paths.Settings()
    dl = deadlock_root or st.deadlock_root()
    if not dl:
        raise ToolError("Deadlock folder not found (Setup tab).")
    exe = s2v or st.source2viewer()
    if not exe or not os.path.isfile(exe):
        raise ToolError("Source2Viewer-CLI.exe not found (set the path in Source2 settings).")
    clips = _all_clips(code, workspace_root, dl)
    if progress:
        progress(0.1, "Checking which of the %d clips can play" % len(clips))
    tmp = tempfile.mkdtemp(prefix="s2probe_")
    try:
        cmd = [exe, "-i", paths.deadlock_pak01(dl), "-f", model_path(code, workspace_root, dl),
               "--gltf_export_format", "glb", "--gltf_export_animations", "--gltf_compose_additive",
               "--gltf_mesh_list", "none_", "-q", "-o", tmp]
        _rc, text = run_tool(cmd, cwd=tmp, timeout=timeout)
        glbs = [os.path.join(dp, fn) for dp, _dn, fns in os.walk(tmp) for fn in fns
                if fn.endswith(".glb") and not fn.endswith("_physics.glb")]
        if not glbs:
            raise ToolError("Source2Viewer exported no glTF for %s.\n%s" % (code, text[-600:]), text)
        playable = playable_animations(gltf.Gltf.load(glbs[0]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not playable:
        raise ToolError("Source2Viewer exported no animation for %s; clip list left as is." % code)
    bad = {c.name for c in clips if c.gltf_name not in playable}
    _write_unplayable(code, workspace_root, True, bad | unplayable_clips(code, workspace_root))
    if progress:
        progress(1.0, "%d clips can't play" % len(bad))
    return sorted(bad)
