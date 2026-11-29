"""Source 1 compiled model reader (.mdl + .vvd + .dx90.vtx) -> scene.Scene.

Supports studiohdr versions 44-49 (GMod = 48/49), LOD 0 only, up to 3 weights per vertex.
Flexes / morphs are skipped (their counts are logged at DEBUG level).

Public API:
    load_scene(mdl_path, bodygroups="default"|"all") -> Scene
    material_search_paths(mdl_path) -> list[str]
"""
from __future__ import annotations

import logging
import os
import struct
from typing import Dict, List, Optional, Tuple

from ..scene import Attachment, Bone, Material, Mesh, Scene, Skeleton, quat_normalize

log = logging.getLogger(__name__)

__all__ = ["load_scene", "material_search_paths", "MdlError"]


class MdlError(Exception):
    pass


# --------------------------------------------------------------------------- helpers
def _cstr(data: bytes, off: int) -> str:
    if off < 0 or off >= len(data):
        return ""
    end = data.find(b"\0", off)
    if end < 0:
        end = len(data)
    return data[off:end].decode("utf-8", "replace")


def _fixed_str(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


class _Header:
    """The handful of studiohdr_t fields we need (offsets are identical for v44-v49)."""

    def __init__(self, d: bytes):
        if len(d) < 408 or d[:4] != b"IDST":
            raise MdlError("not a Source 1 .mdl (bad magic)")
        self.version = struct.unpack_from("<i", d, 4)[0]
        if not 44 <= self.version <= 49:
            raise MdlError("unsupported MDL version %d (supported: 44-49)" % self.version)
        self.checksum = struct.unpack_from("<i", d, 8)[0]
        self.name = _fixed_str(d[12:76])
        (self.numbones, self.boneindex,
         self.numbonecontrollers, self.bonecontrollerindex,
         self.numhitboxsets, self.hitboxsetindex,
         self.numlocalanim, self.localanimindex,
         self.numlocalseq, self.localseqindex,
         _actver, _evidx,
         self.numtextures, self.textureindex,
         self.numcdtextures, self.cdtextureindex,
         self.numskinref, self.numskinfamilies, self.skinindex,
         self.numbodyparts, self.bodypartindex,
         self.numattachments, self.attachmentindex) = struct.unpack_from("<23i", d, 156)
        self.hull = struct.unpack_from("<6f", d, 104)
        self.flags = struct.unpack_from("<i", d, 152)[0]


# --------------------------------------------------------------------------- MDL sections
def _read_bones(d: bytes, h: _Header) -> List[Bone]:
    bones = []
    for i in range(h.numbones):
        o = h.boneindex + i * 216
        nameoff, parent = struct.unpack_from("<ii", d, o)
        px, py, pz, qx, qy, qz, qw = struct.unpack_from("<7f", d, o + 32)
        bones.append(Bone(_cstr(d, o + nameoff), parent, (px, py, pz), quat_normalize((qx, qy, qz, qw))))
    return bones


def _cd_textures(d: bytes, h: _Header) -> List[str]:
    out = []
    for i in range(h.numcdtextures):
        (off,) = struct.unpack_from("<i", d, h.cdtextureindex + i * 4)
        out.append(_cstr(d, off).replace("\\", "/"))
    return out


def _read_textures(d: bytes, h: _Header) -> List[str]:
    out = []
    for i in range(h.numtextures):
        o = h.textureindex + i * 64
        (nameoff,) = struct.unpack_from("<i", d, o)
        out.append(_cstr(d, o + nameoff).replace("\\", "/"))
    return out


def _skin_family0(d: bytes, h: _Header, ntex: int) -> List[int]:
    if h.numskinref <= 0 or h.skinindex <= 0:
        return list(range(ntex))
    return list(struct.unpack_from("<%dh" % h.numskinref, d, h.skinindex))


class _MdlMesh:
    __slots__ = ("material", "numvertices", "vertexoffset", "numflexes")


class _MdlModel:
    __slots__ = ("name", "numvertices", "vertexindex", "meshes")


class _BodyPart:
    __slots__ = ("name", "models")


def _read_bodyparts(d: bytes, h: _Header) -> List[_BodyPart]:
    parts = []
    for bi in range(h.numbodyparts):
        bo = h.bodypartindex + bi * 16
        nameoff, nmodels, _base, modelindex = struct.unpack_from("<4i", d, bo)
        bp = _BodyPart()
        bp.name = _cstr(d, bo + nameoff)
        bp.models = []
        for mi in range(nmodels):
            mo = bo + modelindex + mi * 148
            m = _MdlModel()
            m.name = _fixed_str(d[mo:mo + 64])
            (_type, _radius, nmeshes, meshindex, nverts, vertindex) = struct.unpack_from("<ifiiii", d, mo + 64)
            m.numvertices = nverts
            m.vertexindex = vertindex // 48  # byte offset in vvd -> vertex index
            m.meshes = []
            for k in range(nmeshes):
                so = mo + meshindex + k * 116
                material, _mdlidx, snv, svo, nflex = struct.unpack_from("<5i", d, so)
                mm = _MdlMesh()
                mm.material, mm.numvertices, mm.vertexoffset, mm.numflexes = material, snv, svo, nflex
                m.meshes.append(mm)
            bp.models.append(m)
        parts.append(bp)
    return parts


# --------------------------------------------------------------------------- VVD
def _read_vvd(path: str, checksum: int):
    with open(path, "rb") as f:
        d = f.read()
    if d[:4] != b"IDSV":
        raise MdlError("bad VVD magic: " + path)
    (ver, csum, nlods) = struct.unpack_from("<iii", d, 4)
    lodverts = struct.unpack_from("<8i", d, 16)
    nfix, fixstart, vstart, _tstart = struct.unpack_from("<4i", d, 48)
    if csum != checksum:
        log.warning("VVD checksum %d != MDL checksum %d", csum, checksum)
    # LOD0 vertex order = apply fixups (all fixups with lod >= 0 are part of LOD 0)
    ranges: List[Tuple[int, int]] = []
    if nfix > 0:
        for i in range(nfix):
            lod, src, num = struct.unpack_from("<3i", d, fixstart + i * 12)
            if lod >= 0:
                ranges.append((src, num))
    else:
        ranges.append((0, lodverts[0]))
    verts = []
    ST = struct.Struct("<3f4B3f3f2f")
    for src, num in ranges:
        base = vstart + src * 48
        for v in ST.iter_unpack(d[base:base + num * 48]):
            verts.append(v)
    return verts


# --------------------------------------------------------------------------- VTX
# (StripGroupHeader size, StripHeader size): classic = 25/27, extended (CS:GO-era, + topology fields) = 33/35
_VTX_LAYOUTS = ((25, 27), (33, 35))


def _vtx_layout_ok(d: bytes, base: int, nsg: int, sg_size: int, strip_size: int) -> bool:
    """True when every strip group / strip header at ``base`` parses to in-bounds offsets and counts."""
    n = len(d)
    if base < 0 or base + nsg * sg_size > n:
        return False
    for g in range(nsg):
        go = base + g * sg_size
        nv, vo, ni, io, ns, so = struct.unpack_from("<6i", d, go)
        if min(nv, vo, ni, io, ns, so) < 0 or ns > 0xFFFF or nv > 0xFFFF * 4 or ni > 0xFFFFFF:
            return False
        if go + vo + nv * 9 > n or go + io + ni * 2 > n or go + so + ns * strip_size > n:
            return False
        for s in range(ns):
            sni, sio, snv, svo = struct.unpack_from("<4i", d, go + so + s * strip_size)
            if min(sni, sio, snv, svo) < 0 or sio + sni > ni or svo + snv > nv:
                return False
    return True


def _detect_vtx_layout(d: bytes, base: int, nsg: int) -> Tuple[int, int]:
    """(strip group header size, strip header size): try the classic 25/27 layout first and accept it only
    if everything validates inside the file; otherwise the extended 33/35 layout."""
    if nsg <= 0:
        return _VTX_LAYOUTS[0]
    for sg_size, strip_size in _VTX_LAYOUTS:
        try:
            if _vtx_layout_ok(d, base, nsg, sg_size, strip_size):
                return sg_size, strip_size
        except struct.error:
            continue
    raise MdlError("VTX strip groups do not parse with either the 25- or 33-byte header layout")


def _read_vtx_lod0(path: str):
    """Return per bodypart, per model: list of meshes; each mesh = list of (strip-group triangle lists).

    Each triangle list item is a list of (origMeshVertID triplets) flattened: [i0,i1,i2,...] of orig ids.
    """
    with open(path, "rb") as f:
        d = f.read()
    (ver, _cache, _mbs, _mbt, _mbv, _csum, nlods, _mro, nbp, bpo) = struct.unpack_from("<iiHHiiiiii", d, 0)
    if ver != 7:
        raise MdlError("unsupported VTX version %d" % ver)
    result = []
    for b in range(nbp):
        bo = bpo + b * 8
        nmodels, modeloff = struct.unpack_from("<ii", d, bo)
        models = []
        for m in range(nmodels):
            mo = bo + modeloff + m * 8
            nl, lodoff = struct.unpack_from("<ii", d, mo)
            meshes = []
            if nl > 0:
                lo = mo + lodoff  # LOD 0
                nmesh, meshoff = struct.unpack_from("<ii", d, lo)
                for k in range(nmesh):
                    me = lo + meshoff + k * 9
                    nsg, sgoff = struct.unpack_from("<ii", d, me)
                    groups = []
                    sg_size, strip_size = _detect_vtx_layout(d, me + sgoff, nsg)
                    for g in range(nsg):
                        go = me + sgoff + g * sg_size
                        nv, vo, ni, io, ns, so = struct.unpack_from("<6i", d, go)
                        vorig = [struct.unpack_from("<H", d, go + vo + j * 9 + 4)[0] for j in range(nv)]
                        tris = []
                        for s in range(ns):
                            sp = go + so + s * strip_size
                            sni, sio, _snv, _svo, _sbones, sflags = struct.unpack_from("<iiiihB", d, sp)
                            idx = struct.unpack_from("<%dH" % sni, d, go + io + sio * 2)
                            if sflags & 1:  # trilist
                                for j in range(0, sni - 2, 3):
                                    tris.append((vorig[idx[j]], vorig[idx[j + 1]], vorig[idx[j + 2]]))
                            elif sflags & 2:  # tristrip
                                for j in range(sni - 2):
                                    a, bb, c = idx[j], idx[j + 1], idx[j + 2]
                                    if a == bb or bb == c or a == c:
                                        continue
                                    if j & 1:
                                        a, bb = bb, a
                                    tris.append((vorig[a], vorig[bb], vorig[c]))
                        groups.append(tris)
                    meshes.append(groups)
            models.append(meshes)
        result.append(models)
    return result


# --------------------------------------------------------------------------- public
def material_search_paths(mdl_path: str) -> List[str]:
    """The $cdmaterials directories stored in the MDL (forward slashes, trailing '/')."""
    with open(mdl_path, "rb") as f:
        d = f.read()
    h = _Header(d)
    out = []
    for p in _cd_textures(d, h):
        p = p.replace("\\", "/")
        if p and not p.endswith("/"):
            p += "/"
        out.append(p)
    return out


def _find_materials_root(mdl_path: str) -> Optional[str]:
    cur = os.path.dirname(os.path.abspath(mdl_path))
    for _ in range(8):
        cand = os.path.join(cur, "materials")
        if os.path.isdir(cand):
            return cand
        nxt = os.path.dirname(cur)
        if nxt == cur:
            break
        cur = nxt
    return None


def load_scene(mdl_path: str, bodygroups: str = "default") -> Scene:
    if bodygroups not in ("default", "all"):
        raise ValueError("bodygroups must be 'default' or 'all'")
    base = os.path.splitext(mdl_path)[0]
    with open(mdl_path, "rb") as f:
        d = f.read()
    h = _Header(d)
    scene = Scene(source_path=mdl_path)
    scene.skeleton = Skeleton(_read_bones(d, h))
    nb = len(scene.skeleton.bones)

    cds = material_search_paths(mdl_path)
    texnames = _read_textures(d, h)
    skin0 = _skin_family0(d, h, len(texnames))
    mat_root = _find_materials_root(mdl_path)

    def resolve_vmt(name: str) -> str:
        n = name.replace("\\", "/")
        if mat_root:
            for cd in cds or [""]:
                p = os.path.join(mat_root, cd, n + ".vmt")
                if os.path.isfile(p):
                    return "materials/" + (cd + n).replace("//", "/") + ".vmt"
        return "materials/" + ((cds[0] if cds else "") + n) + ".vmt"

    mat_cache: Dict[int, int] = {}

    def material_for(mesh_mat: int) -> int:
        tex = skin0[mesh_mat] if 0 <= mesh_mat < len(skin0) else mesh_mat
        if tex in mat_cache:
            return mat_cache[tex]
        name = texnames[tex] if 0 <= tex < len(texnames) else "material_%d" % tex
        short = name.split("/")[-1]
        scene.materials.append(Material(name=short, path=resolve_vmt(name)))
        mat_cache[tex] = len(scene.materials) - 1
        return mat_cache[tex]

    parts = _read_bodyparts(d, h)
    verts = _read_vvd(base + ".vvd", h.checksum)
    vtx_path = base + ".dx90.vtx"
    if not os.path.isfile(vtx_path):
        for alt in (".dx80.vtx", ".sw.vtx", ".vtx"):
            if os.path.isfile(base + alt):
                vtx_path = base + alt
                break
    vtx = _read_vtx_lod0(vtx_path)

    flex_total = 0
    for bi, bp in enumerate(parts):
        want = range(len(bp.models)) if bodygroups == "all" else range(min(1, len(bp.models)))
        for mi in want:
            model = bp.models[mi]
            if model.numvertices == 0 or not model.meshes:
                continue
            mesh_name = bp.name if bodygroups == "default" else "%s_%s" % (
                bp.name, os.path.splitext(os.path.basename(model.name))[0] or str(mi))
            mesh = Mesh(name=mesh_name)
            start = model.vertexindex
            for vi in range(start, start + model.numvertices):
                v = verts[vi]
                mesh.positions.append((v[7], v[8], v[9]))
            nuv = []
            nrm = []
            for vi in range(start, start + model.numvertices):
                v = verts[vi]
                nrm.append((v[10], v[11], v[12]))
                nuv.append((v[13], 1.0 - v[14]))  # DirectX v (top=0) -> v=0 at bottom
                nbn = v[6]
                ws = []
                tot = 0.0
                for k in range(min(nbn, 3)):
                    w = v[k]
                    if w > 0.0:
                        ws.append((v[3 + k], w))
                        tot += w
                if tot > 0.0:
                    ws = [(b, w / tot) for b, w in ws]
                else:
                    ws = [(0, 1.0)]
                mesh.weights.append(ws)
            vtx_meshes = vtx[bi][mi] if bi < len(vtx) and mi < len(vtx[bi]) else []
            for k, mm in enumerate(model.meshes):
                flex_total += mm.numflexes
                if k >= len(vtx_meshes):
                    continue
                matidx = material_for(mm.material)
                off = mm.vertexoffset
                for tris in vtx_meshes[k]:
                    for a, b, c in tris:
                        # Source winding is clockwise; flip to CCW for the shared (right-handed) convention
                        mesh.faces.append((a + off, c + off, b + off))
                        mesh.face_materials.append(matidx)
            for f in mesh.faces:
                for v in f:
                    mesh.normals.append(nrm[v])
                    mesh.uvs.append(nuv[v])
            for v in mesh.weights:
                for bn, _w in v:
                    if bn >= nb:
                        raise MdlError("weight references bone %d >= %d" % (bn, nb))
            scene.meshes.append(mesh)
            log.debug("mesh %s: %d verts, %d tris", mesh_name, len(mesh.positions), len(mesh.faces))
    log.debug("MDL %s v%d: %d bones, %d meshes, %d materials, flexes skipped: %d",
              mdl_path, h.version, nb, len(scene.meshes), len(scene.materials), flex_total)

    for i in range(h.numattachments):
        o = h.attachmentindex + i * 92
        nameoff, _flags, bone = struct.unpack_from("<iIi", d, o)
        m = struct.unpack_from("<12f", d, o + 12)  # 3x4 row-major
        rot = _mat_to_quat((m[0], m[1], m[2]), (m[4], m[5], m[6]), (m[8], m[9], m[10]))
        pos = (m[3], m[7], m[11])
        bname = scene.skeleton.bones[bone].name if 0 <= bone < nb else ""
        scene.attachments.append(Attachment(_cstr(d, o + nameoff), bname, pos, rot))
    return scene


def _mat_to_quat(r0, r1, r2):
    """Rotation matrix (rows r0,r1,r2) -> quaternion (x,y,z,w)."""
    import math
    m00, m01, m02 = r0
    m10, m11, m12 = r1
    m20, m21, m22 = r2
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        q = (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        q = ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        q = ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    return quat_normalize(q)
