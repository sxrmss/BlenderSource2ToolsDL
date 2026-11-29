"""DMX animation reader (``DmeChannelsClip`` with ``DmeVector3Log`` / ``DmeQuaternionLog`` channels targeting a
joint's ``DmeTransform`` position / orientation) -> ``NamedAnimation`` (Source space, local, inches).

The DMX skeleton is already in Source space, so no axis conversion is needed (unlike glTF).
"""
from __future__ import annotations

from typing import List, Optional

from ..scene import AnimFrame, quat_normalize
from . import dmx
from .gltf import NamedAnimation, _slerp


def _joint_names(root):
    """Joint names (parent-first) and parent indices from the file's DmeModel skeleton."""
    sk = root.get("skeleton")
    names, parents = [], []
    if sk is None:
        return names, parents

    def walk(el, parent):
        for c in el.get("children") or []:
            if c.type != "DmeJoint":
                continue
            names.append(c.name)
            parents.append(parent)
            walk(c, len(names) - 1)
    walk(sk, -1)
    return names, parents


def _layer(log):
    layers = log.get("layers") or []
    return layers[0] if layers else None


def _interp(times, values, t, is_quat):
    n = len(times)
    if n == 0:
        return None
    if n == 1 or t <= times[0]:
        return values[0]
    if t >= times[-1]:
        return values[-1]
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if times[mid] <= t:
            lo = mid
        else:
            hi = mid
    dt = times[lo + 1] - times[lo]
    u = (t - times[lo]) / dt if dt > 0 else 0.0
    a, b = values[lo], values[lo + 1]
    if is_quat:
        return _slerp(tuple(a), tuple(b), u)
    return tuple(a[i] + (b[i] - a[i]) * u for i in range(3))


def load_animations(path, names: Optional[List[str]] = None, fps: Optional[float] = None) -> List[NamedAnimation]:
    """Read every animation clip of a DMX AnimFile (usually one per file)."""
    root = dmx.load(path)
    jnames, parents = _joint_names(root)
    index = {n: i for i, n in enumerate(jnames)}
    alist = root.get("animationList")
    out = []
    if alist is None:
        return out
    for clip in alist.get("animations") or []:
        tf = clip.get("timeFrame")
        start = float(tf.get("start", 0.0)) if tf is not None else 0.0
        dur = float(tf.get("duration", 0.0)) if tf is not None else 0.0
        rate = fps or float(clip.get("frameRate", 30.0) or 30.0)
        tracks = {}
        for ch in clip.get("channels") or []:
            tgt = ch.get("toElement")
            attr = ch.get("toAttribute")
            log = ch.get("log")
            if tgt is None or log is None or attr not in ("position", "orientation"):
                continue
            lay = _layer(log)
            if lay is None:
                continue
            times = [float(x) for x in lay.get("times")]
            tracks.setdefault(tgt.name, {})[attr] = (times, list(lay.get("values")), attr == "orientation")
        if not tracks:
            continue
        tmax = dur
        for tr in tracks.values():
            for times, _v, _q in tr.values():
                if times:
                    tmax = max(tmax, times[-1] - start) if dur <= 0 else tmax
        bone_names = list(jnames)
        bparents = list(parents)
        for nm in tracks:
            if nm not in index:  # animated transform not in the skeleton (should not happen)
                index[nm] = len(bone_names)
                bone_names.append(nm)
                bparents.append(-1)
        cname = clip.name or "".join(p for p in [] ) or ""
        base = path.replace("\\", "/").rsplit("/", 1)[-1]
        if base.lower().endswith(".dmx"):
            base = base[:-4]
        anim = NamedAnimation(name=cname or base, fps=rate, bones=bone_names, parents=bparents, duration=tmax)
        if names is not None and anim.name not in names:
            continue
        nframes = max(1, int(round(tmax * rate)) + 1)
        for f in range(nframes):
            t = start + f / rate
            fr = AnimFrame()
            for nm, tr in tracks.items():
                if "position" not in tr or "orientation" not in tr:
                    continue
                p = _interp(*tr["position"][:2], t, False)
                q = _interp(*tr["orientation"][:2], t, True)
                fr.transforms[index[nm]] = (tuple(p), quat_normalize(tuple(q)))
            anim.frames.append(fr)
        out.append(anim)
    return out
