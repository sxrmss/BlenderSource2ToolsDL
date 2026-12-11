"""Replace a hero's animation clips (``.vnmclip_c``).

A clip is rebuilt from the game's own: Source2Viewer decompiles it (timing, events, root motion and a DMX), the
new poses are written into that DMX, and CS2's resourcecompiler compiles it.

CS2's compiler knows how to build clips, but its list of file types leaves them out.  ``toolchain`` makes a folder
of hard links to CS2's tools next to the game, holding its own copy of that list; CS2's files are not changed.
"""
from __future__ import annotations

import os
import re
import shutil
from typing import Callable, Dict, List, Optional, Tuple

from .. import checks, scene as S
from ..formats import dmx, dmx_anim, kv3, vpk
from . import paths
from ._run import ToolError, run_tool

__all__ = ["ClipError", "ClipSource", "toolchain", "extract", "check", "is_played", "write", "compile_clips", "PoseTrack"]

TOOLS_DIR = "dlblend_tools"
ADDON = "dlblend_clips"
_LINKED = ("core", "csgo")                  # game folders the compiler reads
_TYPES = "assettypes_common.txt"
_NEW_TYPES = '''
		dlblend_nmskel_asset =
		{
			_class = "CResourceAssetTypeInfo"
			m_FriendlyName = "Skeleton"
			m_Ext = "vnmskel"
			m_CompilerIdentifier = "CompileNmSkeleton"
			m_Blocks = [ { m_BlockID = "DATA" m_Encoding = "RESOURCE_ENCODING_KV3" }, ]
		}
		dlblend_nmclip_asset =
		{
			_class = "CResourceAssetTypeInfo"
			m_FriendlyName = "Animation clip"
			m_Ext = "vnmclip"
			m_CompilerIdentifier = "CompileNmClip"
			m_CompileDependsOnResourceTypes = [ "vnmskel", "vnmclip" ]
			m_Blocks = [ { m_BlockID = "DATA" m_Encoding = "RESOURCE_ENCODING_KV3" }, ]
		}
'''
_OK = re.compile(r"OK:\s*\d+ compiled, 0 failed")

PoseTrack = Dict[str, List[Tuple[Optional[tuple], tuple]]]     # {bone: [(position or None, rotation)] per frame}


class ClipError(ToolError):
    pass


# --------------------------------------------------------------------------- tools
def _link_file(src: str, dst: str) -> None:
    if os.path.exists(dst):
        if os.path.samefile(src, dst):
            return
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def add_clip_types(text: str) -> str:
    """CS2's asset type list with clips and skeletons added."""
    if re.search(r'm_Ext\s*=\s*"vnmclip"', text):
        return text
    m = re.search(r"^\s*assettypes\s*=\s*\{", text, re.M)
    if m is None:
        raise ClipError("CS2's %s has an unknown layout." % _TYPES)
    return text[:m.end()] + _NEW_TYPES + text[m.end():]


def toolchain(cs2_root: str) -> str:
    """The linked copy of CS2's tools (made or brought up to date); returns its root folder."""
    import _winapi
    root = os.path.join(cs2_root, TOOLS_DIR)
    src_bin, dst_bin = os.path.join(cs2_root, "game", "bin"), os.path.join(root, "game", "bin")
    if not os.path.isfile(paths.resourcecompiler(cs2_root)):
        raise ClipError("resourcecompiler.exe not found: install Counter-Strike 2 Workshop Tools.")
    for dp, _dn, fns in os.walk(os.path.join(src_bin, "win64")):
        d = os.path.join(dst_bin, os.path.relpath(dp, src_bin))
        os.makedirs(d, exist_ok=True)
        for fn in fns:
            if not fn.endswith(".mdmp"):
                _link_file(os.path.join(dp, fn), os.path.join(d, fn))
    for fn in os.listdir(src_bin):
        if fn.endswith(".txt") and fn != _TYPES:
            _link_file(os.path.join(src_bin, fn), os.path.join(dst_bin, fn))
    with open(os.path.join(src_bin, _TYPES), "r", encoding="utf-8") as f:
        types = add_clip_types(f.read())
    with open(os.path.join(dst_bin, _TYPES), "w", encoding="utf-8") as f:
        f.write(types)
    for name in _LINKED:
        link, target = os.path.join(root, "game", name), os.path.join(cs2_root, "game", name)
        if not os.path.isdir(link) and os.path.isdir(target):
            _winapi.CreateJunction(target, link)
    return root


def _known_events(cs2_root: str) -> Optional[set]:
    """The clip event classes this compiler can build."""
    dll = os.path.join(cs2_root, "game", "bin", "win64", "resourcecompiler.dll")
    try:
        with open(dll, "rb") as f:
            return {m.decode("ascii") for m in re.findall(rb"CNmClipDocEvent_\w+", f.read())}
    except OSError:
        return None


# --------------------------------------------------------------------------- the game's clip
class ClipSource(object):
    """A decompiled game clip: ``path`` (game path without extension), ``doc`` (its .vnmclip), ``dmx`` (its
    animation), ``skeleton`` (game path of its .vnmskel), ``folder`` (the decompiled content)."""

    def __init__(self, path, doc, dmx_path, skeleton, folder):
        self.path, self.doc, self.dmx, self.skeleton, self.folder = path, doc, dmx_path, skeleton, folder

    @property
    def additive(self) -> bool:
        return str(self.doc.root.get("m_additiveType") or "None") not in ("None", "")

    def animation(self):
        return dmx_anim.load_animations(self.dmx)[0]


def extract(deadlock_root: str, clip_path: str, out_dir: str, s2v: Optional[str] = None) -> ClipSource:
    """Decompile the clip ``models/.../clips/<name>`` and its skeleton."""
    exe = s2v or paths.find_source2viewer()
    if not exe or not os.path.isfile(exe):
        raise ClipError("Source2Viewer-CLI.exe not found (set the path in Source2 settings).")
    pak = paths.deadlock_pak01(deadlock_root)
    os.makedirs(out_dir, exist_ok=True)

    def get(vpath):
        out = os.path.join(out_dir, *vpath.split("/"))
        if not os.path.isfile(out):
            _rc, text = run_tool([exe, "-i", pak, "-f", vpath + "_c", "-d", "-o", out_dir], cwd=out_dir, timeout=300,
                                 check=False)
            if not os.path.isfile(out):
                raise ClipError("Could not read %s from the game." % vpath, text)
        return out

    doc = kv3.load(get(clip_path + ".vnmclip"))
    skeleton = str(doc.root.get("m_animationSkeletonName") or "")
    animation = os.path.join(out_dir, *str(doc.root.get("m_sourceFilename") or "").split("/"))
    if not skeleton or not os.path.isfile(animation):
        raise ClipError("%s has no animation of its own." % clip_path.rsplit("/", 1)[-1])
    get(skeleton)
    return ClipSource(clip_path, doc, animation, skeleton, out_dir)


def check(src: ClipSource) -> None:
    """Raise :class:`ClipError` when the clip can't be rebuilt."""
    if src.additive:
        raise ClipError("%s is layered on top of other animations, so it can't be replaced."
                        % src.path.rsplit("/", 1)[-1])


def is_played(deadlock_root: str, clip_path: str) -> bool:
    """Whether one of the game's animation graphs plays the clip ``models/.../clips/<name>`` directly."""
    pak = vpk.VpkReader(paths.deadlock_pak01(deadlock_root))
    name = (clip_path + ".vnmclip").lower().encode("ascii", "replace")
    return any(name in pak.read(p) for p in pak.entries if p.endswith(".vnmgraph_c"))


# --------------------------------------------------------------------------- new poses
def _worlds(anim, frame):
    out = [None] * len(anim.bones)
    for i, p in enumerate(anim.parents):
        pos, rot = frame.transforms.get(i, ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
        if p >= 0:
            pp, pq = out[p]
            pos = tuple(a + b for a, b in zip(pp, S.quat_rotate(pq, pos)))
            rot = S.quat_normalize(S.quat_mul(pq, rot))
        out[i] = (pos, rot)
    return out


_SIDE = re.compile(r"_([LR])(?=_|$)")


def _follows(name: str) -> str:
    """The bone an IK target goes with: ``leg_L_IKTARGET`` -> ``ankle_L``, ``weaponHand_R`` -> ``hand_R``."""
    low, side = name.lower(), _SIDE.search(name)
    if side is None:
        return ""
    if "iktarget" in low:
        return ("ankle_" if "leg" in low else "hand_" if "arm" in low or "hand" in low else "") + side.group(1)
    return "hand_" + side.group(1) if low.startswith("weaponhand_") else ""


def follow_targets(old, new) -> None:
    """Move the IK targets of the animation ``new`` along with the hands and feet that moved since ``old``, or the
    game pulls the limbs back to where they were."""
    index = {n.lower(): i for i, n in enumerate(old.bones)}
    pairs = [(i, index[_follows(n).lower()]) for i, n in enumerate(old.bones) if _follows(n).lower() in index]
    for fo, fn in zip(old.frames, new.frames):
        wo, wn = _worlds(old, fo), _worlds(new, fn)
        for t, j in pairs:
            if t not in fn.transforms:
                continue
            (jp, jq), (tp, tq) = wo[j], wo[t]
            inv = S.quat_conj(jq)
            local_p = S.quat_rotate(inv, tuple(a - b for a, b in zip(tp, jp)))
            local_q = S.quat_mul(inv, tq)
            np_, nq = wn[j]
            pos = tuple(a + b for a, b in zip(np_, S.quat_rotate(nq, local_p)))
            rot = S.quat_normalize(S.quat_mul(nq, local_q))
            parent = new.parents[t]
            if parent >= 0:
                pp, pq = wn[parent]
                inv = S.quat_conj(pq)
                pos, rot = S.quat_rotate(inv, tuple(a - b for a, b in zip(pos, pp))), S.quat_mul(inv, rot)
            fn.transforms[t] = (pos, S.quat_normalize(rot))


def _resample(track, n):
    m = len(track)
    if m == n or m == 0:
        return track
    from ..formats.gltf import _slerp
    out = []
    for k in range(n):
        x = k * (m - 1) / float(max(n - 1, 1))
        i = min(int(x), m - 1)
        j, u = min(i + 1, m - 1), x - i
        (p0, q0), (p1, q1) = track[i], track[j]
        p = None if p0 is None else tuple(a + (b - a) * u for a, b in zip(p0, p1))
        out.append((p, _slerp(tuple(q0), tuple(q1), u)))
    return out


def _stretch(anim, n):
    """The frames of ``anim`` spread over ``n``."""
    m = len(anim.frames)
    tracks = {i: _resample([f.transforms[i] for f in anim.frames], n) for i in anim.frames[0].transforms
              if all(i in f.transforms for f in anim.frames)}
    return [S.AnimFrame({i: t[k if m > 1 else 0] for i, t in tracks.items()}) for k in range(n)]


ROOTS = ("root_motion",)              # moved by the game: always the original's


def _lean(q) -> float:
    """How upright the rotation ``q`` keeps things: 1 = it only turns about the vertical."""
    return S.quat_rotate(q, (0.0, 0.0, 1.0))[2]


def root_turn(root, pose_root) -> Optional[tuple]:
    """The rotation that brings poses local to the root bone into the clip's own root, or None when they fit.

    The root of a clip's DMX lies on its side (its Y is up), the one of a loaded clip stands (Z up); whatever else
    the posed root does is motion, which stays the game's."""
    inv = S.quat_conj(root)
    if _lean(S.quat_mul(pose_root, inv)) >= _lean(pose_root):
        return None
    return inv


def write(src: ClipSource, poses: PoseTrack, out_dir: str, known_events: Optional[set] = None,
          own_length: bool = False) -> List[str]:
    """Write the clip with new ``poses`` (local to each bone's parent; a position of None keeps the original's)
    as sources under ``out_dir``.  The clip keeps its length: poses of another length are stretched over it,
    unless ``own_length`` gives it theirs (for menus: in a match the game counts on the original's).
    Returns the kinds of events that had to be left out."""
    check(src)
    import copy
    old = src.animation()
    was = len(old.frames)
    n = max((len(t) for t in poses.values()), default=was) if own_length else was
    if n != was:
        old.frames = _stretch(old, n)
    new = copy.deepcopy(old)
    index = {b.lower(): i for i, b in enumerate(old.bones)}
    roots = {index[r] for r in ROOTS if r in index}
    posed = next((t[0][1] for b, t in poses.items() if b.lower() in ROOTS and t), None)
    for bone, track in poses.items():
        i = index.get(bone.lower())
        if i is None or bone.lower() in ROOTS or not track:
            continue
        for frame, (pos, rot) in zip(new.frames, _resample(track, n)):
            if i in frame.transforms:
                if posed is not None and old.parents[i] in roots and old.parents[i] in frame.transforms:
                    turn = root_turn(frame.transforms[old.parents[i]][1], posed)
                    if turn is not None:
                        pos = S.quat_rotate(turn, pos) if pos is not None else None
                        rot = S.quat_mul(turn, tuple(rot))
                frame.transforms[i] = (tuple(pos) if pos is not None else frame.transforms[i][0],
                                       S.quat_normalize(tuple(rot)))
    follow_targets(old, new)

    root = dmx.load(src.dmx)
    step = 1.0 / old.fps
    for clip in root.get("animationList").get("animations"):
        if n != was:
            clip.get("timeFrame").set("duration", "time", (n - 1) * step)
        for ch in clip.get("channels"):
            el, attr = ch.get("toElement"), ch.get("toAttribute")
            i = index.get(el.name.lower()) if el is not None else None
            if i is None or attr not in ("position", "orientation") or (n == was and el.name.lower() in ROOTS):
                continue
            if not all(i in f.transforms for f in new.frames):
                continue
            layer = ch.get("log").get("layers")[0]
            k = 0 if attr == "position" else 1
            layer.set("times", "time_array", [f * step for f in range(n)])
            layer.set("values", layer.type_of("values"), [tuple(f.transforms[i][k]) for f in new.frames])

    doc = copy.deepcopy(src.doc)
    dropped = set()
    longer = (n - 1) / float(max(was - 1, 1))
    for track in doc.root.get("m_eventTracks") or []:
        keep = []
        for e in track["m_events"]:
            if known_events is not None and e["_class"] not in known_events:
                dropped.add(e["_class"].replace("CNmClipDocEvent_", ""))
            else:
                for key in ("m_flStartTime", "m_flDuration"):
                    if n != was and key in e:
                        e[key] = float(e[key]) * longer
                keep.append(e)
        track["m_events"][:] = keep
    doc.root["m_eventTracks"][:] = [t for t in doc.root["m_eventTracks"] if t["m_events"]]

    def target(rel):
        p = os.path.join(out_dir, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    dmx.save(root, target(doc.root["m_sourceFilename"]))
    kv3.dump(doc, target(src.path + ".vnmclip"))
    skel = kv3.load(os.path.join(src.folder, *src.skeleton.split("/")))
    for rel in (src.skeleton, skel.root["m_sourceFilename"]):
        shutil.copyfile(os.path.join(src.folder, *rel.split("/")), target(rel))
    return sorted(dropped)


# --------------------------------------------------------------------------- compile
def compile_clips(deadlock_root: str, cs2_root: str, clips: Dict[str, PoseTrack], work_dir: str,
                  s2v: Optional[str] = None, log: Optional[Callable] = None, own_length=(),
                  problems: Optional[List[str]] = None) -> Dict[str, str]:
    """Build the clips ``{game path without extension: poses}``; returns ``{game path of the .vnmclip_c: file}``.
    ``work_dir`` keeps the sources; ``own_length``: the paths of the clips that take the length of their poses.
    ``problems`` collects what looks wrong with the new clips (``core.checks``)."""
    root = toolchain(cs2_root)
    events = _known_events(cs2_root)
    content = os.path.join(root, "content", "csgo_addons", ADDON)
    game = os.path.join(root, "game", "csgo_addons", ADDON)
    for d in (content, game):
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
    with open(os.path.join(game, "addoninfo.txt"), "w") as f:
        f.write('"AddonInfo"\n{\n}\n')
    sources = os.path.join(work_dir, "original")
    rc = os.path.join(root, "game", "bin", "win64", "resourcecompiler.exe")
    out: Dict[str, str] = {}
    for path, poses in clips.items():
        src = extract(deadlock_root, path, sources, s2v)
        for d in (content, os.path.join(work_dir, "content")):
            dropped = write(src, poses, d, events, path in own_length)
        if dropped and log:
            log("animation %s: CS2's compiler can't build its %s events (footsteps and the like stay silent)" % (
                path.rsplit("/", 1)[-1], ", ".join(dropped)))
        if problems is not None:
            made = dmx_anim.load_animations(os.path.join(content, *src.doc.root["m_sourceFilename"].split("/")))[0]
            problems += checks.check_clip(path.rsplit("/", 1)[-1], made, src.animation())
        clip = os.path.join(content, *(path + ".vnmclip").split("/"))
        _code, text = run_tool([rc, "-nop4", "-fshallow", "-i", clip], cwd=os.path.dirname(rc), timeout=600, check=False)
        made = os.path.join(game, *(path + ".vnmclip_c").split("/"))
        if not _OK.search(text) or not os.path.isfile(made):
            raise ClipError("The animation %s did not compile.\n%s" % (path.rsplit("/", 1)[-1], "\n".join(
                ln.strip() for ln in text.splitlines() if "rror" in ln)[-900:] or text[-900:]), text)
        out[path.lower() + ".vnmclip_c"] = made
    return out
