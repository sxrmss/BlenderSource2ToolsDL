"""DMX "model" datamodel <-> :class:`source2_tools.scene.Scene`  (Source 2 / ModelDoc model format 22).

Public API::

    load_scene(path)  -> Scene
    save_scene(scene, path, encoding="binary")     # "binary" = binary 9, "keyvalues2" = text
    scene_from_dmx(root) / scene_to_dmx(scene)     # element-graph level (no file IO)

Findings from real Source2Viewer-decompiled Deadlock files (necro/*.dmx, binary 9 / model 22)
--------------------------------------------------------------------------------------------
* ``DmeModel.jointList`` = every ``DmeJoint`` in parent-before-child order (bone N == scene bone N,
  root first, the DmeModel itself is NOT listed), followed by the mesh ``DmeDag`` elements.
  ``blendindices$0`` values index this list.  ``DmeModel.children`` = the root joint(s) followed by one
  ``DmeDag`` per mesh; ``DmeJoint.children`` hold the child joints.  ``baseStates`` holds a single
  ``DmeTransformsList`` with one identity ``DmeTransform``.
* One ``DmeDag`` -> ``DmeMesh`` per *material*; each mesh has exactly one ``DmeFaceSet`` whose
  ``DmeMaterial.mtlName`` is the full path *with* extension
  (``models/heroes_wip/necro/materials/necro_upper.vmat``).  Mesh dag transforms are identity there; any
  non-identity dag transform chain is baked into the vertex positions/normals on read.
* ``DmeVertexData`` (``currentState``; ``bindState`` is null): ``position$0``/``normal$0``/``texcoord$0``
  (+ tangent/color/texcoord$1, ignored) are *indexed* through ``<stream>Indices`` per **corner**; the
  ``DmeFaceSet.faces`` array holds *corner ids* (not vertex ids) with ``-1`` terminating each polygon.
  ``blendindices$0`` / ``blendweights$0`` are per *position vertex*, not indexed, length
  ``nverts * jointCount`` (4 on Deadlock), padded with index 0 / weight 0.
* UV convention: ``DmeVertexData.flipVCoordinates`` says whether the stored v is already OpenGL-style
  (v=0 at bottom, flag = 1, what Blender Source Tools writes) or DirectX/Source-style (v=0 at the top,
  flag = 0).  Every Source2Viewer-decompiled Deadlock file has flag 0 -> stored v is top-origin.
  The Scene convention is v=0 at the bottom, so on READ v_scene = 1 - v when the flag is 0 (kept as is
  when 1) and on WRITE this module emits flag 0 with v = 1 - v_scene, identical to Source2Viewer.
"""
from __future__ import annotations

import logging
import os
import uuid

from . import dmx
from .dmx import Element
from .. import scene as S

log = logging.getLogger(__name__)

__all__ = ["load_scene", "save_scene", "scene_from_dmx", "scene_to_dmx"]

_IDENT_Q = (0.0, 0.0, 0.0, 1.0)
_ZERO3 = (0.0, 0.0, 0.0)
MAX_INFLUENCES = 4

# stream name candidates: (Source 2 model>=18 name, legacy name)
_STREAMS = {
    "position": ("position$0", "positions"),
    "normal": ("normal$0", "normals"),
    "uv": ("texcoord$0", "textureCoordinates"),
    "weights": ("blendweights$0", "jointWeights"),
    "indices": ("blendindices$0", "jointIndices"),
}


# =========================================================================== READ
def load_scene(path):
    """Read a model DMX (binary 1-9 / keyvalues2) into a Scene.  Animation-only files yield the skeleton."""
    root = dmx.load(path)
    sc = scene_from_dmx(root)
    sc.source_path = str(path)
    return sc


def _nq(q):
    """Normalise a quaternion only when it is visibly off unit length (keeps float32 data bit-exact)."""
    q = tuple(q)
    n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]
    return q if abs(n2 - 1.0) < 1e-5 else S.quat_normalize(q)


def _is_identity(pos, rot):
    return (abs(pos[0]) < 1e-9 and abs(pos[1]) < 1e-9 and abs(pos[2]) < 1e-9
            and abs(rot[0]) < 1e-9 and abs(rot[1]) < 1e-9 and abs(rot[2]) < 1e-9 and abs(rot[3] - 1.0) < 1e-9)


def _xform(el):
    t = el.get("transform") if el is not None else None
    if t is None:
        return _ZERO3, _IDENT_Q
    return tuple(t.get("position", _ZERO3)), tuple(t.get("orientation", _IDENT_Q))


def _find_model(root):
    for key in ("model", "skeleton"):
        m = root.get(key)
        if m is not None and m.type == "DmeModel":
            return m
    from .dmx import collect_elements
    for e in collect_elements(root):
        if e.type == "DmeModel":
            return e
    return None


def scene_from_dmx(root):
    sc = S.Scene()
    model = _find_model(root)
    if model is None:
        return sc
    joint_list = list(model.get("jointList", []) or [])
    children = list(model.get("children", []) or [])

    # does this file use DmeJoint for bones? (else: shapeless DmeDags in jointList are the bones)
    has_joint_type = any(e is not None and e.type == "DmeJoint" for e in joint_list) or _any_joint(children)

    def is_joint(e):
        if e.type == "DmeJoint":
            return True
        return (not has_joint_type) and e.type == "DmeDag" and e.get("shape") is None and e in joint_list

    # --- hierarchy walk: joints (parent-first DFS) and mesh dags with accumulated transforms
    joints = []          # elements
    parent_of = {}       # id(el) -> parent joint element or None
    mesh_dags = []       # (dag, chain_pos, chain_rot, parent_joint_el)

    def walk(el, parent_joint, cpos, crot, depth=0):
        for c in el.get("children", []) or []:
            if c is None or depth > 512:
                continue
            p, q = _xform(c)
            if is_joint(c):
                joints.append(c)
                parent_of[id(c)] = parent_joint
                walk(c, c, _compose_pos(cpos, crot, p), _compose_rot(crot, q), depth + 1)
            else:
                np_, nq = _compose_pos(cpos, crot, p), _compose_rot(crot, q)
                shape = c.get("shape")
                if shape is not None and shape.type == "DmeMesh":
                    mesh_dags.append((c, np_, nq, parent_joint))
                walk(c, parent_joint, np_, nq, depth + 1)

    walk(model, None, _ZERO3, _IDENT_Q)

    # prefer jointList order when it is a valid parent-first permutation of the hierarchy joints
    jset = {id(e) for e in joints}
    ordered = [e for e in joint_list if e is not None and id(e) in jset]
    if len(ordered) == len(joints):
        seen = set()
        ok = True
        for e in ordered:
            par = parent_of[id(e)]
            if par is not None and id(par) not in seen:
                ok = False
                break
            seen.add(id(e))
        if ok:
            joints = ordered
    bone_index = {id(e): i for i, e in enumerate(joints)}
    for e in joints:
        par = parent_of[id(e)]
        pos, rot = _xform(e)
        sc.skeleton.bones.append(S.Bone(name=e.name, parent=-1 if par is None else bone_index[id(par)],
                                        position=pos, rotation=_nq(rot)))

    # jointList index -> bone index (identity-based; non-joints -> -1)
    jl_map = [bone_index.get(id(e), -1) if e is not None else -1 for e in joint_list]

    mat_key = {}
    used_names = {}
    for dag, cpos, crot, pj in mesh_dags:
        mesh = _read_mesh(sc, dag, dag.get("shape"), cpos, crot, jl_map, mat_key)
        if mesh is None:
            continue
        n = used_names.get(mesh.name, 0)
        used_names[mesh.name] = n + 1
        if n:
            mesh.name = "%s_%d" % (mesh.name, n)
        if pj is not None:
            mesh.parent_bone = bone_index.get(id(pj), -1)
        sc.meshes.append(mesh)
    return sc


def _any_joint(children, depth=0):
    for c in children:
        if c is None:
            continue
        if c.type == "DmeJoint":
            return True
        if depth < 64 and _any_joint(c.get("children", []) or [], depth + 1):
            return True
    return False


def _compose_pos(ppos, prot, lpos):
    if _is_identity(ppos, prot):
        return tuple(lpos)
    r = S.quat_rotate(prot, lpos)
    return (ppos[0] + r[0], ppos[1] + r[1], ppos[2] + r[2])


def _compose_rot(prot, lrot):
    if prot == _IDENT_Q:
        return tuple(lrot)
    return S.quat_normalize(S.quat_mul(prot, lrot))


def _stream(vd, key):
    """Return (values, indices_or_None, name) for a logical stream, trying Source 2 then legacy names."""
    for name in _STREAMS[key]:
        if name in vd:
            return vd[name], vd.get(name + "Indices"), name
    return None, None, None


def _read_mesh(sc, dag, shape, cpos, crot, jl_map, mat_key):
    vd = shape.get("currentState") or shape.get("bindState")
    if vd is None:
        bs = shape.get("baseStates") or []
        vd = bs[0] if bs else None
    if vd is None:
        return None
    pos_vals, pos_idx, _ = _stream(vd, "position")
    if pos_vals is None:
        return None
    nverts = len(pos_vals)
    ident = _is_identity(cpos, crot)
    if ident:
        positions = list(pos_vals)
    else:
        positions = []
        for p in pos_vals:
            r = S.quat_rotate(crot, p)
            positions.append((cpos[0] + r[0], cpos[1] + r[1], cpos[2] + r[2]))
    nrm_vals, nrm_idx, _ = _stream(vd, "normal")
    uv_vals, uv_idx, _ = _stream(vd, "uv")
    colors = vd.get("color$0")
    color_indices = vd.get("color$0Indices")
    if vd.type_of("color$0") == "color_array":
        colors = [tuple(c / 255 for c in rgba) for rgba in colors]
    flip = bool(vd.get("flipVCoordinates", False))
    if nrm_vals is not None and not ident:
        nrm_vals = [S.quat_rotate(crot, n) for n in nrm_vals]

    mesh = S.Mesh(name=dag.name or shape.name or "mesh", positions=positions)
    extra = []
    for name in vd.get("vertexFormat", []) or []:
        if name.startswith("texcoord$") and name != "texcoord$0" and name in vd:
            extra.append(name)
    extra_streams = {n: (vd[n], vd.get(n + "Indices")) for n in extra}
    for n in extra:
        mesh.extra_uvs[n] = []

    faces, fmats, normals, uvs = mesh.faces, mesh.face_materials, mesh.normals, mesh.uvs
    for fs in shape.get("faceSets", []) or []:
        mat_el = fs.get("material")
        mtl = (mat_el.get("mtlName") if mat_el is not None else "") or (mat_el.name if mat_el is not None else "")
        if not mtl:
            mtl = fs.name or "default"
        mi = mat_key.get(mtl)
        if mi is None:
            short = os.path.splitext(mtl.replace("\\", "/").rsplit("/", 1)[-1])[0] or mtl
            if any(m.name == short for m in sc.materials):
                short = "%s_%d" % (short, len(sc.materials))
            sc.materials.append(S.Material(name=short, path=mtl))
            mi = mat_key[mtl] = len(sc.materials) - 1
        poly = []
        for c in fs.get("faces", []) or []:
            if c >= 0:
                poly.append(c)
                continue
            if len(poly) >= 3:
                faces.append(tuple([pos_idx[k] for k in poly] if pos_idx is not None else poly))
                fmats.append(mi)
                if colors:
                    mesh.corner_colors.extend(colors[color_indices[k] if color_indices is not None else k]
                                              for k in poly)
                if nrm_vals is not None:
                    normals.extend([nrm_vals[nrm_idx[k] if nrm_idx is not None else k] for k in poly])
                if uv_vals is not None:
                    for k in poly:
                        u = uv_vals[uv_idx[k] if uv_idx is not None else k]
                        uvs.append((u[0], u[1] if flip else 1.0 - u[1]))
                for n, (vals, idx) in extra_streams.items():
                    lst = mesh.extra_uvs[n]
                    for k in poly:
                        u = vals[idx[k] if idx is not None else k]
                        lst.append((u[0], u[1] if flip else 1.0 - u[1]))
            poly = []
    for name in vd.get("vertexFormat", []) or []:
        if not name.startswith("cloth_") or name not in vd:
            continue
        vals, idx = vd[name], vd.get(name + "Indices")
        out = [0.0] * nverts
        for c in range(len(pos_idx) if pos_idx is not None else nverts):
            out[pos_idx[c] if pos_idx is not None else c] = float(vals[idx[c] if idx is not None else c])
        mesh.vertex_floats[name.split("$")[0]] = out
    # skin
    w_vals, w_idx, _ = _stream(vd, "weights")
    i_vals, i_idx, _ = _stream(vd, "indices")
    jc = int(vd.get("jointCount", 0) or 0)
    if w_vals is not None and i_vals is not None and jc > 0:
        corner_stream = []
        if w_idx is not None or i_idx is not None:
            corner_stream = [c for fs in (shape.get("faceSets") or []) for c in fs.get("faces", [])]
        mesh.weights = _read_weights(nverts, jc, w_vals, i_vals, jl_map, w_idx, i_idx, pos_idx, mesh.faces,
                                     corner_stream)
    return mesh


def _read_weights(nverts, jc, w_vals, i_vals, jl_map, w_idx, i_idx, pos_idx, faces, corner_stream):
    if w_idx is not None or i_idx is not None:
        # indexed skin streams: resolve per corner onto position vertices (first corner wins)
        flat_w = [0.0] * (nverts * jc)
        flat_i = [0] * (nverts * jc)
        done = set()
        for c in corner_stream:
            if c < 0:
                continue
            v = pos_idx[c] if pos_idx is not None else c
            if v in done:
                continue
            done.add(v)
            wi = w_idx[c] if w_idx is not None else c
            ii = i_idx[c] if i_idx is not None else c
            flat_w[v * jc:(v + 1) * jc] = w_vals[wi * jc:(wi + 1) * jc]
            flat_i[v * jc:(v + 1) * jc] = i_vals[ii * jc:(ii + 1) * jc]
        w_vals, i_vals = flat_w, flat_i
    out = []
    nmap = len(jl_map)
    for v in range(nverts):
        b = v * jc
        acc = {}
        dropped = False
        for k in range(b, b + jc):
            w = w_vals[k]
            if w <= 0.0:
                continue
            ji = i_vals[k]
            bi = jl_map[ji] if 0 <= ji < nmap else -1
            if bi < 0:
                dropped = True
                continue
            acc[bi] = acc.get(bi, 0.0) + w
        lst = list(acc.items())
        if dropped and lst:
            tot = sum(w for _b, w in lst)
            if tot > 0:
                lst = [(bi, w / tot) for bi, w in lst]
        out.append(lst)
    return out


# =========================================================================== WRITE
def save_scene(scene, path, encoding="binary", name=None):
    """Write a Scene as a model-22 DMX.  encoding: "binary" (binary 9, default) or "keyvalues2" (text, v1)."""
    root = scene_to_dmx(scene, name or os.path.splitext(os.path.basename(str(path)))[0])
    dmx.save(root, path, encoding=encoding, format_name="model", format_version=22)
    return root


def _vec3(v):
    return (float(v[0]), float(v[1]), float(v[2]))


def _make_transform(pos, rot, name=None):
    e = Element("DmeTransform", name or "")
    e.set("position", "vector3", _vec3(pos))
    e.set("orientation", "quaternion", tuple(float(c) for c in _nq(rot)))
    return e


def _prune_weights(weights, nverts, nbones, mesh_name):
    """Return (list per vertex of [(bone, w)...] pruned to 4 and renormalised, max_count, n_pruned, n_empty)."""
    out = []
    pruned = empty = 0
    mx = 0
    for v in range(nverts):
        lst = [(b, w) for b, w in (weights[v] if v < len(weights) else []) if w > 0.0 and 0 <= b < nbones]
        if len(lst) > MAX_INFLUENCES:
            lst.sort(key=lambda bw: -bw[1])
            lst = lst[:MAX_INFLUENCES]
            pruned += 1
        if lst:
            tot = sum(w for _b, w in lst)
            if tot > 0 and abs(tot - 1.0) > 1e-6:
                lst = [(b, w / tot) for b, w in lst]
        else:
            empty += 1
        mx = max(mx, len(lst))
        out.append(lst)
    if pruned:
        log.warning("%s: %d vertices had more than %d influences; pruned to the strongest %d and renormalised",
                    mesh_name, pruned, MAX_INFLUENCES, MAX_INFLUENCES)
    if empty:
        log.warning("%s: %d vertices have no skin weights", mesh_name, empty)
    return out, mx


def _dedupe(values):
    """values: list of tuples -> (unique list, per-item index list)."""
    table, uniq, idx = {}, [], []
    for v in values:
        i = table.get(v)
        if i is None:
            i = table[v] = len(uniq)
            uniq.append(v)
        idx.append(i)
    return uniq, idx


def scene_to_dmx(scene, name="model"):
    bones = scene.skeleton.bones
    nb = len(bones)
    root = Element("DmElement", "root")
    model = Element("DmeModel", name)
    root.set("skeleton", "element", model).set("model", "element", model)
    tags = Element("DmeExportTags", "exportTags").set("source", "string", "Generated with Source2 Tools for Maya")
    root.set("exportTags", "element", tags)

    model.set("transform", "element", _make_transform(_ZERO3, _IDENT_Q))
    model.set("shape", "element", None).set("visible", "bool", True)

    # ---- joints
    jel = []
    for b in bones:
        j = Element("DmeJoint", b.name)
        j.set("transform", "element", _make_transform(b.position, b.rotation, b.name))
        j.set("shape", "element", None).set("visible", "bool", True)
        j.set("children", "element_array", [])
        jel.append(j)
    top = []
    for i, b in enumerate(bones):
        if 0 <= b.parent < i:
            jel[b.parent].get("children").append(jel[i])
        else:
            top.append(jel[i])

    # ---- meshes
    dags = []
    for mesh in scene.meshes:
        dag = _write_mesh(scene, mesh, nb)
        if dag is not None:
            dags.append(dag)

    model.set("children", "element_array", top + dags)
    model.set("jointList", "element_array", jel + dags)
    tl = Element("DmeTransformsList", "")
    tl.set("transforms", "element_array", [_make_transform(_ZERO3, _IDENT_Q)])
    model.set("baseStates", "element_array", [tl])
    ax = Element("DmeAxisSystem", "")
    ax.set("upAxis", "int", 3).set("forwardParity", "int", 1).set("coordSys", "int", 0)
    model.set("axisSystem", "element", ax)
    return root


def _write_mesh(scene, mesh, nbones):
    errs = mesh.validate()
    if errs:
        raise ValueError("invalid mesh: " + "; ".join(errs))
    if not mesh.faces:
        log.warning("%s: mesh has no faces, skipped", mesh.name)
        return None
    nverts = len(mesh.positions)
    ncorners = mesh.corner_count()

    vd = Element("DmeVertexData", "bind")
    fmt = []
    vd.set("vertexFormat", "string_array", fmt)

    # skin (rigid meshes bound to a bone are written as fully weighted to that bone)
    weights = mesh.weights
    if not weights and mesh.parent_bone >= 0:
        weights = [[(mesh.parent_bone, 1.0)] for _ in range(nverts)]
    if weights:
        skin, jc = _prune_weights(weights, nverts, nbones, mesh.name)
        jc = MAX_INFLUENCES      # Source2Viewer files always use 4 slots; unused slots are padded (0, 0.0)
    else:
        skin, jc = None, 0
    vd.set("jointCount", "int", jc)
    vd.set("flipVCoordinates", "bool", False)

    corner_vert = [v for f in mesh.faces for v in f]
    vd.set("position$0", "vector3_array", [_vec3(p) for p in mesh.positions])
    vd.set("position$0Indices", "int_array", corner_vert)
    fmt.append("position$0")

    def add_uv(stream, uvs):
        vals, idx = _dedupe([(float(u[0]), 1.0 - float(u[1])) for u in uvs])
        vd.set(stream, "vector2_array", vals)
        vd.set(stream + "Indices", "int_array", idx)
        fmt.append(stream)

    if mesh.uvs:
        add_uv("texcoord$0", mesh.uvs)
    if mesh.normals:
        vals, idx = _dedupe([_vec3(n) for n in mesh.normals])
        vd.set("normal$0", "vector3_array", vals)
        vd.set("normal$0Indices", "int_array", idx)
        fmt.append("normal$0")
    k = 0
    for _n, uvs in mesh.extra_uvs.items():
        if len(uvs) == ncorners:
            k += 1
            add_uv("texcoord$%d" % k, uvs)
    for name, vals in mesh.vertex_floats.items():
        stream = name + "$0"
        vd.set(stream, "float_array", [float(v) for v in vals])
        vd.set(stream + "Indices", "int_array", corner_vert)
        fmt.append(stream)
    if skin is not None:
        flat_i, flat_w = [], []
        pad_i, pad_w = [0] * jc, [0.0] * jc
        for lst in skin:
            n = len(lst)
            flat_i.extend([b for b, _w in lst])
            flat_w.extend([w for _b, w in lst])
            if n < jc:
                flat_i.extend(pad_i[:jc - n])
                flat_w.extend(pad_w[:jc - n])
        vd.set("blendindices$0", "int_array", flat_i)
        vd.set("blendweights$0", "float_array", flat_w)
        fmt.extend(["blendindices$0", "blendweights$0"])

    # face sets, one per material used
    by_mat = {}
    order = []
    c = 0
    fmats = mesh.face_materials
    for fi, f in enumerate(mesh.faces):
        mi = fmats[fi] if fmats else 0
        lst = by_mat.get(mi)
        if lst is None:
            lst = by_mat[mi] = []
            order.append(mi)
        lst.extend(range(c, c + len(f)))
        lst.append(-1)
        c += len(f)
    facesets = []
    for mi in order:
        if 0 <= mi < len(scene.materials):
            mat = scene.materials[mi]
            mtl = mat.path or mat.name
            fname = mat.name
        else:
            mtl, fname = "default", "default"
        me = Element("DmeMaterial", "")
        me.set("mtlName", "string", mtl)
        fs = Element("DmeFaceSet", fname)
        fs.set("faces", "int_array", by_mat[mi]).set("material", "element", me)
        facesets.append(fs)

    shape = Element("DmeMesh", mesh.name)
    shape.set("visible", "bool", True)
    shape.set("bindState", "element", None)
    shape.set("currentState", "element", vd)
    shape.set("baseStates", "element_array", [vd])
    shape.set("deltaStates", "element_array", [])
    shape.set("faceSets", "element_array", facesets)
    shape.set("deltaStateWeights", "vector2_array", [])
    shape.set("deltaStateWeightsLagged", "vector2_array", [])

    dag = Element("DmeDag", mesh.name)
    dag.set("transform", "element", _make_transform(_ZERO3, _IDENT_Q))
    dag.set("shape", "element", shape).set("visible", "bool", True)
    dag.set("children", "element_array", [])
    return dag
