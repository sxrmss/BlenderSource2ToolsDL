"""Pure-python glTF 2.0 / GLB reader focused on skeleton animation -> ``scene.Animation``.

Reads JSON + binary buffers (GLB chunk, ``data:`` URIs, external files), accessors (all component types,
normalized, byteStride, sparse), the node hierarchy and animations (LINEAR / STEP / CUBICSPLINE samplers on
translation / rotation; scale is ignored, Source bones have none).  No numpy.

Convention of Source2Viewer's glTF export (verified against the decompiled DMX skeleton and animations):
  * glTF world is Y-up, +Z forward, METERS: ``gltf = (src.y, src.z, src.x) * 0.0254`` (src = Source Z-up inches).
  * Only the root bone (``root_motion``) differs from the DMX/Source local transform: VRF folds the axis change
    into it (identity in glTF, (0.5, 0.5, 0.5, 0.5) in Source).  Every other bone local transform is identical
    to Source apart from the translation unit (m -> inch).
So scene space = ``C^-1 * gltf`` (left multiplication, positions permuted) for root bones and plain
inch-scaled translations / unchanged rotations for child bones.
"""
from __future__ import annotations

import base64
import json
import math
import os
import struct
from dataclasses import dataclass, field
from typing import List

from ..scene import Animation, AnimFrame, Bone, Skeleton, quat_mul, quat_normalize

METERS_TO_INCH = 1.0 / 0.0254
_C_INV = (0.5, 0.5, 0.5, 0.5)  # rotation x->y->z->x: glTF Y-up axes -> Source Z-up, v -> (v.z, v.x, v.y)

_COMP = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


class GltfError(Exception):
    pass


@dataclass
class NamedAnimation(Animation):
    """``scene.Animation`` whose frame keys (bone indices) are described by ``bones`` (index -> bone name).

    ``frames[i].transforms[bone_index] = (pos, rot)``: LOCAL (parent-relative) Source-space transforms
    (inches, quaternion xyzw).  ``parents`` holds the bone parent indices (-1 = root).
    """
    bones: List[str] = field(default_factory=list)
    parents: List[int] = field(default_factory=list)
    duration: float = 0.0
    additive: bool = False

    @property
    def frame_count(self):
        return len(self.frames)

    def bone_index(self, name):
        low = name.lower()
        for i, n in enumerate(self.bones):
            if n.lower() == low:
                return i
        return -1

    def tracks(self):
        """``{bone name: [(pos, rot) per frame]}`` for bones keyed in every frame."""
        out = {}
        for i, nm in enumerate(self.bones):
            seq = [fr.transforms[i] for fr in self.frames if i in fr.transforms]
            if seq and len(seq) == len(self.frames):
                out[nm] = seq
        return out


# --------------------------------------------------------------------------- container
def _parse_container(data, base_dir=""):
    glb_bin = None
    if data[:4] == b"glTF":
        _magic, version, length = struct.unpack_from("<4sII", data, 0)
        if version != 2:
            raise GltfError("unsupported GLB version %d" % version)
        off = 12
        js = None
        end = min(length, len(data))
        while off + 8 <= end:
            clen, ctype = struct.unpack_from("<II", data, off)
            chunk = data[off + 8: off + 8 + clen]
            if ctype == 0x4E4F534A:
                js = json.loads(chunk.decode("utf-8"))
            elif ctype == 0x004E4942 and glb_bin is None:
                glb_bin = chunk
            off += 8 + clen
        if js is None:
            raise GltfError("GLB has no JSON chunk")
    else:
        js = json.loads(data.decode("utf-8"))
    buffers = []
    for i, b in enumerate(js.get("buffers", [])):
        uri = b.get("uri")
        if uri is None:
            if glb_bin is None:
                raise GltfError("buffer %d has no data" % i)
            buffers.append(glb_bin)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            from urllib.parse import unquote
            with open(os.path.join(base_dir, unquote(uri)), "rb") as f:
                buffers.append(f.read())
    return js, buffers


def _decompose(m):
    """Column-major 4x4 matrix -> (translation, quaternion, scale)."""
    t = (m[12], m[13], m[14])
    sx = math.sqrt(m[0] ** 2 + m[1] ** 2 + m[2] ** 2) or 1.0
    sy = math.sqrt(m[4] ** 2 + m[5] ** 2 + m[6] ** 2) or 1.0
    sz = math.sqrt(m[8] ** 2 + m[9] ** 2 + m[10] ** 2) or 1.0
    r00, r10, r20 = m[0] / sx, m[1] / sx, m[2] / sx
    r01, r11, r21 = m[4] / sy, m[5] / sy, m[6] / sy
    r02, r12, r22 = m[8] / sz, m[9] / sz, m[10] / sz
    tr = r00 + r11 + r22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = ((r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25 * s)
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2
        q = (0.25 * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s)
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2
        q = ((r01 + r10) / s, 0.25 * s, (r12 + r21) / s, (r02 - r20) / s)
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2
        q = ((r02 + r20) / s, (r12 + r21) / s, 0.25 * s, (r10 - r01) / s)
    return t, quat_normalize(q), (sx, sy, sz)


class Gltf(object):
    """Parsed glTF document with accessor reading."""

    def __init__(self, js, buffers):
        self.js = js
        self.buffers = buffers
        self._cache = {}

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = f.read()
        return cls(*_parse_container(data, os.path.dirname(os.path.abspath(path))))

    @classmethod
    def from_bytes(cls, data, base_dir=""):
        return cls(*_parse_container(data, base_dir))

    def accessor(self, index):
        """Accessor values: list of numbers (SCALAR) or tuples (VECn / MATn); normalized ints -> floats."""
        if index in self._cache:
            return self._cache[index]
        acc = self.js["accessors"][index]
        ct = acc["componentType"]
        fmt, size = _COMP[ct]
        n = acc["count"]
        nc = _NCOMP[acc["type"]]
        flat = [0] * (n * nc)
        if "bufferView" in acc:
            bv = self.js["bufferViews"][acc["bufferView"]]
            buf = self.buffers[bv.get("buffer", 0)]
            base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = bv.get("byteStride") or size * nc
            if stride == size * nc:
                flat = list(struct.unpack_from("<%d%s" % (n * nc, fmt), buf, base))
            else:
                flat = []
                s = struct.Struct("<%d%s" % (nc, fmt))
                for i in range(n):
                    flat.extend(s.unpack_from(buf, base + i * stride))
        sp = acc.get("sparse")
        if sp:
            cnt = sp["count"]
            ib, vb = sp["indices"], sp["values"]
            ibv = self.js["bufferViews"][ib["bufferView"]]
            ifmt = _COMP[ib["componentType"]][0]
            idx = struct.unpack_from("<%d%s" % (cnt, ifmt), self.buffers[ibv.get("buffer", 0)],
                                     ibv.get("byteOffset", 0) + ib.get("byteOffset", 0))
            vbv = self.js["bufferViews"][vb["bufferView"]]
            vals = struct.unpack_from("<%d%s" % (cnt * nc, fmt), self.buffers[vbv.get("buffer", 0)],
                                      vbv.get("byteOffset", 0) + vb.get("byteOffset", 0))
            for k, ix in enumerate(idx):
                flat[ix * nc:(ix + 1) * nc] = vals[k * nc:(k + 1) * nc]
        if acc.get("normalized") and ct != 5126:
            div = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0, 5125: 4294967295.0}[ct]
            flat = [max(v / div, -1.0) for v in flat]
        out = flat if nc == 1 else [tuple(flat[i * nc:(i + 1) * nc]) for i in range(n)]
        self._cache[index] = out
        return out

    def node_trs(self, node):
        if "matrix" in node:
            return _decompose(node["matrix"])
        return (tuple(node.get("translation", (0.0, 0.0, 0.0))),
                tuple(node.get("rotation", (0.0, 0.0, 0.0, 1.0))),
                tuple(node.get("scale", (1.0, 1.0, 1.0))))

    def hierarchy(self):
        """``(order, parent)``: node indices parent-first, and ``parent[node]`` (-1 for top nodes)."""
        nodes = self.js.get("nodes", [])
        parent = [-1] * len(nodes)
        for i, n in enumerate(nodes):
            for c in n.get("children", ()):
                parent[c] = i
        order, seen = [], set()
        stack = [i for i in range(len(nodes) - 1, -1, -1) if parent[i] < 0]
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            order.append(i)
            stack.extend(reversed(nodes[i].get("children", ())))
        return order, parent

    def animation_names(self):
        return [a.get("name", "animation_%d" % i) for i, a in enumerate(self.js.get("animations", []))]

    def bone_nodes(self):
        """Nodes that are skeleton bones: not mesh nodes and not an untransformed top-level container
        (VRF puts a node named after the model on top)."""
        nodes = self.js.get("nodes", [])
        _order, parent = self.hierarchy()
        skip = set()
        for i, n in enumerate(nodes):
            if "mesh" in n or "skin" in n or "camera" in n:
                skip.add(i)
            elif parent[i] < 0 and not any(k in n for k in ("translation", "rotation", "scale", "matrix")):
                skip.add(i)
        return skip


# --------------------------------------------------------------------------- interpolation
def _slerp(a, b, t):
    dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    if dot < 0.0:
        b = (-b[0], -b[1], -b[2], -b[3])
        dot = -dot
    if dot > 0.9995:
        return quat_normalize(tuple(a[i] + (b[i] - a[i]) * t for i in range(4)))
    th = math.acos(max(-1.0, min(1.0, dot)))
    s = math.sin(th)
    w1 = math.sin((1 - t) * th) / s
    w2 = math.sin(t * th) / s
    return tuple(a[i] * w1 + b[i] * w2 for i in range(4))


class _Sampler(object):
    def __init__(self, times, values, interp, is_quat):
        self.times = times
        self.values = values
        self.interp = interp or "LINEAR"
        self.is_quat = is_quat

    def sample(self, t):
        ts = self.times
        n = len(ts)
        vals = self.values
        cub = self.interp == "CUBICSPLINE"
        if n == 0:
            return None

        def val(i):
            return vals[i * 3 + 1] if cub else vals[i]
        if n == 1 or t <= ts[0]:
            return val(0)
        if t >= ts[-1]:
            return val(n - 1)
        lo, hi = 0, n - 1
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if ts[mid] <= t:
                lo = mid
            else:
                hi = mid
        k = lo
        dt = ts[k + 1] - ts[k]
        u = (t - ts[k]) / dt if dt > 0 else 0.0
        if self.interp == "STEP":
            return val(k)
        if cub:
            p0, p1 = vals[k * 3 + 1], vals[(k + 1) * 3 + 1]
            m0, m1 = vals[k * 3 + 2], vals[(k + 1) * 3]
            u2, u3 = u * u, u * u * u
            h00, h10, h01, h11 = 2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u, -2 * u3 + 3 * u2, u3 - u2
            r = tuple(h00 * p0[i] + h10 * dt * m0[i] + h01 * p1[i] + h11 * dt * m1[i] for i in range(len(p0)))
            return quat_normalize(r) if self.is_quat else r
        a, b = val(k), val(k + 1)
        if self.is_quat:
            return _slerp(a, b, u)
        return tuple(a[i] + (b[i] - a[i]) * u for i in range(len(a)))


# --------------------------------------------------------------------------- scene conversion
def _to_scene_local(pos, rot, is_root, scale):
    p = (pos[0] * scale, pos[1] * scale, pos[2] * scale)
    if is_root:
        p = (p[2], p[0], p[1])
        rot = quat_mul(_C_INV, rot)
    return p, quat_normalize(rot)


def _bone_layout(g):
    """``(bone node list parent-first, node -> bone index, bone parents, is_root per bone)``."""
    nodes = g.js.get("nodes", [])
    order, parent = g.hierarchy()
    skip = g.bone_nodes()
    n2b, bone_nodes, parents = {}, [], []
    for ni in order:
        if ni in skip:
            continue
        p = parent[ni]
        while p >= 0 and p in skip:
            p = parent[p]
        n2b[ni] = len(bone_nodes)
        bone_nodes.append(ni)
        parents.append(n2b[p] if p >= 0 else -1)
    return bone_nodes, n2b, parents


def load_skeleton(g, scale=METERS_TO_INCH):
    """glTF nodes -> ``(scene.Skeleton in Source space, node->bone index)`` (bind = node rest TRS)."""
    if not isinstance(g, Gltf):
        g = Gltf.load(g)
    nodes = g.js.get("nodes", [])
    bone_nodes, n2b, parents = _bone_layout(g)
    sk = Skeleton()
    for bi, ni in enumerate(bone_nodes):
        t, r, _s = g.node_trs(nodes[ni])
        pos, rot = _to_scene_local(t, r, parents[bi] < 0, scale)
        sk.bones.append(Bone(name=nodes[ni].get("name", "node_%d" % ni), parent=parents[bi],
                             position=pos, rotation=rot))
    return sk, n2b


def load_animations(path_or_gltf, names=None, fps=30.0, scale=METERS_TO_INCH):
    """All (or the selected ``names``) animations of a glTF/GLB as ``[NamedAnimation]``.

    Sampled at ``fps`` from t=0 to the last key (inclusive) as complete local Source-space poses of every
    node that has a translation or rotation channel (a missing channel keeps the node's rest value).
    """
    g = path_or_gltf if isinstance(path_or_gltf, Gltf) else Gltf.load(path_or_gltf)
    nodes = g.js.get("nodes", [])
    bone_nodes, n2b, parents = _bone_layout(g)
    bone_names = [nodes[ni].get("name", "node_%d" % ni) for ni in bone_nodes]
    wanted = None if names is None else set(names)
    out = []
    for ai, a in enumerate(g.js.get("animations", [])):
        nm = a.get("name", "animation_%d" % ai)
        if wanted is not None and nm not in wanted:
            continue
        tracks = {}
        tmax = 0.0
        for ch in a.get("channels", []):
            tgt = ch.get("target", {})
            ni, path = tgt.get("node"), tgt.get("path")
            if ni not in n2b or path not in ("translation", "rotation"):
                continue
            s = a["samplers"][ch["sampler"]]
            times = list(g.accessor(s["input"]))
            vals = g.accessor(s["output"])
            interp = s.get("interpolation", "LINEAR")
            if path == "rotation" and interp != "CUBICSPLINE":
                vals = [quat_normalize(v) for v in vals]
            tracks.setdefault(ni, {})[path] = _Sampler(times, vals, interp, path == "rotation")
            if times:
                tmax = max(tmax, times[-1])
        nframes = max(1, int(round(tmax * fps)) + 1)
        anim = NamedAnimation(name=nm, fps=fps, bones=bone_names, parents=parents, duration=tmax)
        anim.additive = nm.endswith("_add") or "additive" in nm
        rest = {ni: g.node_trs(nodes[ni]) for ni in tracks}
        for f in range(nframes):
            t = f / fps
            fr = AnimFrame()
            for ni, tr in tracks.items():
                bt, br, _bs = rest[ni]
                pos = tr["translation"].sample(t) if "translation" in tr else bt
                rot = tr["rotation"].sample(t) if "rotation" in tr else br
                bi = n2b[ni]
                fr.transforms[bi] = _to_scene_local(pos, rot, parents[bi] < 0, scale)
            anim.frames.append(fr)
        out.append(anim)
    return out
