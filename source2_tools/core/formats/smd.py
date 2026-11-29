"""Studiomdl Data (.smd, "version 1") reader / writer <-> scene.Scene.

SMD conventions (same as Crowbar / studiomdl / Blender Source Tools):
  * Source space (Z-up, inches); skeleton rotations are RadianEuler (x=roll, y=pitch, z=yaw) local to parent.
  * v=0 at the bottom of the image (identical to the scene convention, no flip).
  * Triangle winding: SMD triangles are counter-clockwise-front in file order, i.e. the right-handed face
    normal of (v0, v1, v2) agrees with the stored vertex normals, the same as the scene.  (Blender Source
    Tools reads/writes the corners in file order with no reversal; studiomdl flips when compiling to the
    clockwise MDL.)  Reader and writer therefore keep the corner order.  Checked on a real MDL: with
    the old swap only 142 of 82548 triangles agreed with their vertex normals.
  * Weight links summing to < 1: the remainder is assigned to the vertex's parent bone (studiomdl).

Public API:
    read_smd(path, name=None) -> Scene
    write_smd(path, scene, mode="reference"|"animation", animation=0, meshes=None, max_links=3)
    parse_smd(text) -> Scene / format_smd(...) -> str
"""
from __future__ import annotations

import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from ..scene import Animation, AnimFrame, Bone, Material, Mesh, Scene, Skeleton, quat_mul, quat_normalize

__all__ = ["read_smd", "write_smd", "parse_smd", "format_smd", "euler_to_quat_rad", "quat_to_euler_rad", "SmdError"]


class SmdError(Exception):
    pass


# --------------------------------------------------------------------------- rotation helpers
def euler_to_quat_rad(rx: float, ry: float, rz: float):
    """Source RadianEuler (roll=x, pitch=y, yaw=z) -> quaternion (x,y,z,w); R = Rz(yaw) Ry(pitch) Rx(roll)."""
    sr, cr = math.sin(rx * 0.5), math.cos(rx * 0.5)
    sp, cp = math.sin(ry * 0.5), math.cos(ry * 0.5)
    sy, cy = math.sin(rz * 0.5), math.cos(rz * 0.5)
    return (sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def quat_to_euler_rad(q):
    """Inverse of euler_to_quat_rad -> (roll_x, pitch_y, yaw_z) radians."""
    x, y, z, w = quat_normalize(q)
    m20 = 2 * (x * z - w * y)
    m21 = 2 * (y * z + w * x)
    m22 = 1 - 2 * (x * x + y * y)
    m10 = 2 * (x * y + w * z)
    m00 = 1 - 2 * (y * y + z * z)
    sp = max(-1.0, min(1.0, -m20))
    pitch = math.asin(sp)
    if abs(sp) > 0.999999:  # gimbal lock
        m01 = 2 * (x * y - w * z)
        m11 = 1 - 2 * (x * x + z * z)
        roll = 0.0
        yaw = math.atan2(-m01, m11)
    else:
        roll = math.atan2(m21, m22)
        yaw = math.atan2(m10, m00)
    return roll, pitch, yaw


# --------------------------------------------------------------------------- reader
_NODE_RE = re.compile(r'^\s*(-?\d+)\s+"([^"]*)"\s+(-?\d+)')


def _f(s: str) -> float:
    return float(s)


def _complete_links(links, parent):
    """studiomdl: weights summing to < 1 give the remainder to the vertex's parent bone; > 1 is normalized."""
    tot = sum(w for _b, w in links)
    if not links:
        return ((parent, 1.0),)
    if tot > 1.0 + 1e-6:
        return tuple((b, w / tot) for b, w in links)
    rem = 1.0 - tot
    if rem > 1e-6:
        out = []
        found = False
        for b, w in links:
            if b == parent:
                w += rem
                found = True
            out.append((b, w))
        if not found:
            out.append((parent, rem))
        return tuple(out)
    return tuple(links)


def parse_smd(text: str, name: str = "smd") -> Scene:
    lines = [ln.strip() for ln in text.replace("\r", "").split("\n")]
    n = len(lines)
    i = 0
    nodes: Dict[int, Tuple[str, int]] = {}
    frames: List[Tuple[int, Dict[int, Tuple[tuple, tuple]]]] = []
    tris: List[Tuple[str, list]] = []
    version_seen = False

    def clean(ln: str) -> str:
        k = ln.find("//")
        if k >= 0:
            ln = ln[:k]
        k = ln.find("#")
        if k == 0:
            ln = ""
        return ln.strip()

    while i < n:
        ln = clean(lines[i])
        i += 1
        if not ln:
            continue
        low = ln.lower()
        if low.startswith("version"):
            version_seen = True
            if ln.split()[1:] and ln.split()[1] != "1":
                raise SmdError("unsupported SMD version " + ln)
        elif low == "nodes":
            while i < n:
                l2 = clean(lines[i])
                i += 1
                if l2.lower() == "end":
                    break
                m = _NODE_RE.match(l2)
                if m:
                    nodes[int(m.group(1))] = (m.group(2), int(m.group(3)))
        elif low == "skeleton":
            cur = None
            while i < n:
                l2 = clean(lines[i])
                i += 1
                if not l2:
                    continue
                if l2.lower() == "end":
                    break
                if l2.lower().startswith("time"):
                    cur = {}
                    frames.append((int(l2.split()[1]), cur))
                    continue
                p = l2.split()
                if cur is not None and len(p) >= 7:
                    cur[int(p[0])] = ((_f(p[1]), _f(p[2]), _f(p[3])), (_f(p[4]), _f(p[5]), _f(p[6])))
        elif low == "triangles":
            while i < n:
                l2 = clean(lines[i])
                if l2.lower() == "end":
                    i += 1
                    break
                if not l2:
                    i += 1
                    continue
                mat = l2
                corners = []
                for k in range(1, 4):
                    p = clean(lines[i + k]).split() if i + k < n else []
                    if len(p) < 9:
                        raise SmdError("bad vertex line near line %d" % (i + k + 1))
                    parent = int(p[0])
                    pos = (_f(p[1]), _f(p[2]), _f(p[3]))
                    nrm = (_f(p[4]), _f(p[5]), _f(p[6]))
                    uv = (_f(p[7]), _f(p[8]))
                    links = []
                    if len(p) > 9:
                        cnt = int(p[9])
                        for j in range(cnt):
                            links.append((int(p[10 + 2 * j]), _f(p[11 + 2 * j])))
                    if not links:
                        links = [(parent, 1.0)]
                    corners.append((parent, pos, nrm, uv, links))
                tris.append((mat, corners))
                i += 4
    if not nodes:
        raise SmdError("SMD has no nodes block")

    # ---- skeleton (reorder so parents precede children)
    ids = sorted(nodes)
    order: List[int] = []
    placed = set()
    pending = list(ids)
    while pending:
        progressed = False
        rest = []
        for nid in pending:
            par = nodes[nid][1]
            if par < 0 or par in placed or par not in nodes:
                order.append(nid)
                placed.add(nid)
                progressed = True
            else:
                rest.append(nid)
        if not progressed:
            raise SmdError("cyclic bone hierarchy")
        pending = rest
    remap = {nid: k for k, nid in enumerate(order)}
    scene = Scene(source_path=name)
    pose0 = frames[0][1] if frames else {}
    for nid in order:
        bname, par = nodes[nid]
        pos, eul = pose0.get(nid, ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
        scene.skeleton.bones.append(Bone(bname, remap.get(par, -1) if par in nodes else -1, pos,
                                         euler_to_quat_rad(*eul)))

    # ---- animation
    if len(frames) > 1:
        anim = Animation(name=os.path.splitext(os.path.basename(name))[0] or "anim", fps=30.0)
        for _t, bones in sorted(frames, key=lambda f: f[0]):
            af = AnimFrame()
            for nid, (pos, eul) in bones.items():
                if nid in remap:
                    af.transforms[remap[nid]] = (pos, euler_to_quat_rad(*eul))
            anim.frames.append(af)
        scene.animations.append(anim)

    # ---- mesh
    if tris:
        mesh = Mesh(name=os.path.splitext(os.path.basename(name))[0] or "mesh")
        vert_map: Dict[tuple, int] = {}
        for mat, corners in tris:
            mname = mat
            if mname.lower().endswith((".vmt", ".bmp", ".tga", ".png")):
                mname = os.path.splitext(mname)[0]
            mi = scene.material_index(mname)
            vids = []
            for parent, pos, nrm, uv, links in corners:
                lk = _complete_links([(remap.get(b, 0), w) for b, w in links if w > 0.0], remap.get(parent, 0))
                key = (pos, lk)
                vi = vert_map.get(key)
                if vi is None:
                    vi = len(mesh.positions)
                    vert_map[key] = vi
                    mesh.positions.append(pos)
                    mesh.weights.append(list(lk))
                vids.append(vi)
            mesh.faces.append(tuple(vids))
            mesh.face_materials.append(mi)
            for corner in corners:
                mesh.normals.append(corner[2])
                mesh.uvs.append(corner[3])
        scene.meshes.append(mesh)
    return scene


def read_smd(path: str, name: Optional[str] = None) -> Scene:
    with open(path, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    sc = parse_smd(text, name or path)
    sc.source_path = path
    return sc


# --------------------------------------------------------------------------- writer
def _fmt(v: float) -> str:
    s = "%.6f" % v
    return "0.000000" if s == "-0.000000" else s


def format_smd(scene: Scene, mode: str = "reference", animation: int = 0,
               meshes: Optional[Sequence[int]] = None, max_links: int = 3) -> str:
    if mode not in ("reference", "animation"):
        raise ValueError("mode must be 'reference' or 'animation'")
    bones = scene.skeleton.bones
    out: List[str] = ["version 1", "nodes"]
    for i, b in enumerate(bones):
        out.append('  %d "%s" %d' % (i, b.name, b.parent))
    out.append("end")
    out.append("skeleton")

    def pose_lines(transforms):
        for i, b in enumerate(bones):
            pos, rot = transforms.get(i, (b.position, b.rotation))
            e = quat_to_euler_rad(rot)
            out.append("    %d  %s %s %s  %s %s %s" % (i, _fmt(pos[0]), _fmt(pos[1]), _fmt(pos[2]),
                                                      _fmt(e[0]), _fmt(e[1]), _fmt(e[2])))

    if mode == "animation" and scene.animations:
        anim = scene.animations[animation]
        for t, fr in enumerate(anim.frames):
            out.append("  time %d" % t)
            pose_lines(fr.transforms)
    else:
        out.append("  time 0")
        pose_lines({})
    out.append("end")

    if mode == "reference":
        out.append("triangles")
        sel = range(len(scene.meshes)) if meshes is None else meshes
        for mi in sel:
            m = scene.meshes[mi]
            corner = 0
            for fi, face in enumerate(m.faces):
                nv = len(face)
                matname = "no_material"
                if m.face_materials and m.face_materials[fi] < len(scene.materials):
                    matname = scene.materials[m.face_materials[fi]].name
                # fan-triangulate polygons
                for k in range(1, nv - 1):
                    out.append(matname)
                    for ci in (0, k, k + 1):  # fan keeps the (counter-clockwise) polygon order
                        vi = face[ci]
                        pos = m.positions[vi]
                        nrm = m.normals[corner + ci] if m.normals else (0.0, 0.0, 1.0)
                        uv = m.uvs[corner + ci] if m.uvs else (0.0, 0.0)
                        if m.weights:
                            ws = sorted(m.weights[vi], key=lambda bw: -bw[1])[:max_links]
                            tot = sum(w for _b, w in ws) or 1.0
                            ws = [(b, w / tot) for b, w in ws]
                        else:
                            ws = [(max(m.parent_bone, 0), 1.0)]
                        parent = ws[0][0] if ws else 0
                        link = " ".join("%d %s" % (b, _fmt(w)) for b, w in ws)
                        out.append("  %d  %s %s %s  %s %s %s  %s %s  %d %s" % (
                            parent, _fmt(pos[0]), _fmt(pos[1]), _fmt(pos[2]),
                            _fmt(nrm[0]), _fmt(nrm[1]), _fmt(nrm[2]), _fmt(uv[0]), _fmt(uv[1]),
                            len(ws), link))
                corner += nv
        out.append("end")
    return "\n".join(out) + "\n"


def write_smd(path: str, scene: Scene, mode: str = "reference", animation: int = 0,
              meshes: Optional[Sequence[int]] = None, max_links: int = 3) -> None:
    text = format_smd(scene, mode, animation, meshes, max_links)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
