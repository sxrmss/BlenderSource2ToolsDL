import itertools
import os
import random
import struct
import time
import zlib

import pytest

from source2_tools.core.formats import mdl, smd, vmt, vtf
from source2_tools.core.scene import Animation, AnimFrame, Bone, Scene, Skeleton

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDON = os.path.join(ROOT, "assets", "workshop_3708308652")
MDL = os.path.join(ADDON, "models", "sht", "syuki_fami.mdl")
MATS = os.path.join(ADDON, "materials")

have_addon = pytest.mark.skipif(not os.path.isfile(MDL), reason="reference addon not extracted")


@pytest.fixture(scope="module")
def scene():
    return mdl.load_scene(MDL)


# --------------------------------------------------------------------------- MDL
@have_addon
def test_mdl_skeleton(scene):
    names = [b.name for b in scene.skeleton.bones]
    assert len(names) == 66
    assert "ValveBiped.Bip01_Pelvis" in names and "ValveBiped.Bip01_Head1" in names
    assert scene.skeleton.bones[0].parent == -1
    assert scene.validate() == []


@have_addon
def test_mdl_counts_match_header(scene):
    with open(MDL, "rb") as f:
        d = f.read()
    h = mdl._Header(d)
    parts = mdl._read_bodyparts(d, h)
    expected_verts = sum(bp.models[0].numvertices for bp in parts)
    assert sum(len(m.positions) for m in scene.meshes) == expected_verts
    # vvd LOD0 total vertex count covers every model of every bodypart
    vvd = open(os.path.splitext(MDL)[0] + ".vvd", "rb").read()
    lod0 = struct.unpack_from("<8i", vvd, 16)[0]
    assert lod0 == sum(m.numvertices for bp in parts for m in bp.models)
    # triangles: independent count straight from the VTX strips (default model of every bodypart)
    vtx = mdl._read_vtx_lod0(os.path.splitext(MDL)[0] + ".dx90.vtx")
    tri_total = sum(len(t) for bp in vtx for mesh in bp[0] for t in mesh)
    assert sum(len(m.faces) for m in scene.meshes) == tri_total > 0


@have_addon
def test_mdl_mesh_data(scene):
    for m in scene.meshes:
        nv = len(m.positions)
        assert len(m.weights) == nv
        assert all(0 <= v < nv for f in m.faces for v in f)
        assert all(len(f) == 3 for f in m.faces)
        assert len(m.normals) == len(m.uvs) == m.corner_count()
        for ws in m.weights:
            assert 1 <= len(ws) <= 3
            assert abs(sum(w for _b, w in ws) - 1.0) < 1e-3
        inside = sum(1 for u, v in m.uvs if -0.01 <= u <= 1.01 and -0.01 <= v <= 1.01)
        assert inside / len(m.uvs) > 0.9
    assert scene.validate() == []


@have_addon
def test_mdl_materials_and_attachments(scene):
    assert len(scene.materials) == 19
    assert all(mat.path.startswith("materials/syuki_fami_materials/") for mat in scene.materials)
    assert mdl.material_search_paths(MDL)[0] == "syuki_fami_materials/"
    assert any(a.name == "eyes" and a.parent_bone == "ValveBiped.Bip01_Head1" for a in scene.attachments)


@have_addon
def test_mdl_model_upright_and_faces_minus_y(scene):
    zs = [p[2] for m in scene.meshes for p in m.positions]
    assert -1 < min(zs) < 2 and 55 < max(zs) < 80
    eyes = next(m for m in scene.meshes if m.name == "eyes")
    head = scene.skeleton.world_transforms()[scene.skeleton.index("ValveBiped.Bip01_Head1")][0]
    assert sum(p[1] for p in eyes.positions) / len(eyes.positions) < head[1]  # eyes are on the -Y side


@have_addon
def test_mdl_all_bodygroups():
    s = mdl.load_scene(MDL, bodygroups="all")
    names = [m.name for m in s.meshes]
    assert "cloth_clothOpen" in names and "eyes_eyes2" in names
    assert len(s.meshes) == 9
    assert s.validate() == []


@have_addon
def test_winding_matches_normals(scene):
    m = next(x for x in scene.meshes if x.name == "body")
    ok = 0
    for fi, f in enumerate(m.faces[:2000]):
        a, b, c = [m.positions[i] for i in f]
        u = [b[i] - a[i] for i in range(3)]
        v = [c[i] - a[i] for i in range(3)]
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        if sum(n[i] * m.normals[fi * 3][i] for i in range(3)) > 0:
            ok += 1
    assert ok > 1950


# --------------------------------------------------------------------------- SMD
def _corner_tuples(sc):
    out = []
    for m in sc.meshes:
        c = 0
        for fi, f in enumerate(m.faces):
            for k, vi in enumerate(f):
                ws = tuple(sorted((b, w) for b, w in m.weights[vi]))
                out.append((m.positions[vi], m.normals[c + k], m.uvs[c + k],
                            sc.materials[m.face_materials[fi]].name, ws))
            c += len(f)
    return out


@have_addon
def test_smd_roundtrip(scene, tmp_path):
    p = str(tmp_path / "ref.smd")
    smd.write_smd(p, scene)
    s2 = smd.read_smd(p)
    assert [(b.name, b.parent) for b in s2.skeleton.bones] == [(b.name, b.parent) for b in scene.skeleton.bones]
    for a, b in zip(scene.skeleton.bones, s2.skeleton.bones):
        assert max(abs(x - y) for x, y in zip(a.position, b.position)) < 1e-4
        assert abs(sum(x * y for x, y in zip(a.rotation, b.rotation))) > 1 - 1e-6
    a, b = _corner_tuples(scene), _corner_tuples(s2)
    assert len(a) == len(b)
    for (pa, na, ua, ma, wa), (pb, nb, ub, mb, wb) in zip(a, b):
        assert max(abs(x - y) for x, y in zip(pa, pb)) < 1e-4
        assert max(abs(x - y) for x, y in zip(na, nb)) < 1e-4
        assert max(abs(x - y) for x, y in zip(ua, ub)) < 1e-4
        assert ma == mb
        assert [bw[0] for bw in wa] == [bw[0] for bw in wb]
        assert all(abs(x[1] - y[1]) < 1e-4 for x, y in zip(wa, wb))
    assert s2.validate() == []


def test_euler_quat_roundtrip():
    for r, p, y in itertools.product((-2.5, -0.4, 0.0, 1.1, 3.0), (-1.4, -0.3, 0.0, 0.9, 1.5),
                                     (-3.0, -1.0, 0.0, 0.7, 2.9)):
        q = smd.euler_to_quat_rad(r, p, y)
        q2 = smd.euler_to_quat_rad(*smd.quat_to_euler_rad(q))
        assert abs(sum(a * b for a, b in zip(q, q2))) > 1 - 1e-9


def test_smd_animation_roundtrip(tmp_path):
    sc = Scene(skeleton=Skeleton([Bone("root", -1, (0, 0, 1), (0, 0, 0, 1)),
                                  Bone("child", 0, (2, 0, 0), smd.euler_to_quat_rad(0.1, 0.2, 0.3))]))
    anim = Animation("walk")
    for t in range(3):
        anim.frames.append(AnimFrame({0: ((t, 0, 1), smd.euler_to_quat_rad(0, 0, 0.1 * t)),
                                      1: ((2, 0, 0), smd.euler_to_quat_rad(0.1 * t, 0, 0))}))
    sc.animations.append(anim)
    p = str(tmp_path / "a.smd")
    smd.write_smd(p, sc, mode="animation")
    s2 = smd.read_smd(p)
    assert len(s2.animations[0].frames) == 3
    assert abs(s2.animations[0].frames[2].transforms[0][0][0] - 2) < 1e-5
    assert not s2.meshes


def test_smd_parse_tolerant():
    text = ('version 1\nnodes\n0 "a b" -1\n1 "c" 0\nend\nskeleton\ntime 0\n0 0 0 0 0 0 0\n1 1 0 0 0 0 0\nend\n'
            'triangles\nmat one // comment\n0 0 0 0 0 0 1 0 0\n0 1 0 0 0 0 1 1 0\n'
            '1 0 1 0 0 0 1 0 1 2 0 0.25 1 0.75\nend\n')
    s = smd.parse_smd(text)
    assert s.skeleton.bones[0].name == "a b" and s.materials[0].name == "mat one"
    assert len(s.meshes[0].faces) == 1
    assert sorted(w for _b, w in s.meshes[0].weights[2]) == [0.25, 0.75]


# --------------------------------------------------------------------------- VTF / VMT
def _make_vtf(w, h, fmt, payload, version=2):
    hdr = bytearray(64)
    hdr[0:4] = b"VTF\0"
    struct.pack_into("<II", hdr, 4, 7, version)
    struct.pack_into("<I", hdr, 12, 64)
    struct.pack_into("<HHIHH", hdr, 16, w, h, 0, 1, 0)
    struct.pack_into("<i", hdr, 52, fmt)
    hdr[56] = 1
    struct.pack_into("<i", hdr, 57, -1)
    return bytes(hdr) + payload


def test_vtf_raw_formats():
    px = bytes([10, 20, 30, 40, 50, 60, 70, 80])  # 2 pixels
    rd = lambda fmt, data: vtf.read_vtf(_make_vtf(2, 1, fmt, data)).rgba  # noqa: E731
    assert rd(0, px) == px
    assert rd(12, px) == bytes([30, 20, 10, 40, 70, 60, 50, 80])
    assert rd(3, px[:6]) == bytes([30, 20, 10, 255, 60, 50, 40, 255])
    assert rd(2, px[:6]) == bytes([10, 20, 30, 255, 40, 50, 60, 255])
    assert rd(16, px) == bytes([30, 20, 10, 255, 70, 60, 50, 255])
    assert rd(1, px) == bytes([40, 30, 20, 10, 80, 70, 60, 50])
    assert rd(11, px) == bytes([20, 30, 40, 10, 60, 70, 80, 50])
    assert rd(5, px[:2]) == bytes([10, 10, 10, 255, 20, 20, 20, 255])
    assert rd(6, px[:4]) == bytes([10, 10, 10, 20, 30, 30, 30, 40])
    assert rd(8, px[:2]) == bytes([255, 255, 255, 10, 255, 255, 255, 20])
    assert rd(22, px[:4]) == bytes([10, 20, 0, 255, 30, 40, 0, 255])


def test_vtf_dxt_handmade():
    blk = struct.pack("<HHI", 0xF800, 0x001F, 0x00000000)  # all index 0 -> c0 = red
    assert vtf.read_vtf(_make_vtf(4, 4, 13, blk)).rgba[0:4] == bytes([255, 0, 0, 255])
    blk = struct.pack("<HHI", 0xF800, 0x001F, 0x55555555)  # all index 1 -> c1 = blue
    assert vtf.read_vtf(_make_vtf(4, 4, 13, blk)).rgba[0:4] == bytes([0, 0, 255, 255])
    # DXT5: alpha0=255 alpha1=0, every 3-bit index = 1 -> alpha 0
    abits = int("001" * 16, 2).to_bytes(6, "little")
    blk = struct.pack("<BB", 255, 0) + abits + struct.pack("<HHI", 0xF800, 0x001F, 0)
    out = vtf.read_vtf(_make_vtf(4, 4, 15, blk)).rgba
    assert out[3] == 0 and out[0] == 255
    # DXT3 explicit 4-bit alpha
    blk = bytes([0x21, 0x43, 0, 0, 0, 0, 0, 0]) + struct.pack("<HHI", 0xF800, 0x001F, 0)
    out = vtf.read_vtf(_make_vtf(4, 4, 14, blk)).rgba
    assert [out[3], out[7], out[11], out[15]] == [1 * 17, 2 * 17, 3 * 17, 4 * 17]


def test_vtf_pure_python_speed_and_numpy_equality():
    w = h = 2048
    nblocks = (w // 4) * (h // 4)
    rnd = random.Random(7)
    pool = [bytes(rnd.getrandbits(8) for _ in range(16)) for _ in range(512)]
    payload = b"".join(pool[(i * 2654435761) % 512] for i in range(nblocks))
    data = _make_vtf(w, h, 15, payload)
    t = time.time()
    a = vtf.read_vtf(data, use_numpy=False)
    dt = time.time() - t
    assert dt < 20, "pure python 2048x2048 DXT5 took %.1fs" % dt
    if vtf._np is not None:
        assert a.rgba == vtf.read_vtf(data, use_numpy=True).rgba


def test_png_writer(tmp_path):
    rgba = bytes([255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0, 1, 2, 3, 4])
    p = str(tmp_path / "t.png")
    vtf.write_png(p, 2, 2, rgba)
    d = open(p, "rb").read()
    assert d[:8] == b"\x89PNG\r\n\x1a\n"
    i = d.index(b"IDAT")
    ln = struct.unpack(">I", d[i - 4:i])[0]
    assert zlib.decompress(d[i + 4:i + 4 + ln]) == b"\0" + rgba[:8] + b"\0" + rgba[8:]


def test_vmt_parse():
    v = vmt.parse_vmt('"VertexLitGeneric"\n{\n // c\n\t$BaseTexture "a/b" \n $bumpmap a/n\n $translucent 1\n'
                      ' Proxies { Foo { x 1 } }\n}')
    assert v["shader"] == "VertexLitGeneric"
    assert v["params"]["$basetexture"] == "a/b" and v["params"]["$bumpmap"] == "a/n"
    assert vmt.material_flags(v)["translucent"] and not vmt.material_flags(v)["alphatest"]
    assert v["params"]["proxies"]["foo"]["x"] == "1"


@have_addon
def test_resolve_textures_and_all_vtfs(tmp_path):
    out = str(tmp_path / "png")
    r = vmt.resolve_textures(os.path.join(MATS, "syuki_fami_materials", "lil d body.vmt"), MATS, out)
    assert os.path.isfile(r["color"]) and os.path.isfile(r["lightwarp"])
    assert open(r["color"], "rb").read(8) == b"\x89PNG\r\n\x1a\n"
    folder = os.path.join(MATS, "syuki_fami_materials")
    n = 0
    for f in os.listdir(folder):
        if f.endswith(".vtf"):
            img = vtf.read_vtf(os.path.join(folder, f))
            assert len(img.rgba) == img.width * img.height * 4
            n += 1
    assert n == 26


# --------------------------------------------------------------------------- VTX layouts (synthetic)
def _build_vtx(extended):
    """Tiny VTX v7: 1 bodypart/model/LOD/mesh with 2 strip groups of 2 trilist strips each."""
    sg_size, st_size = (33, 35) if extended else (25, 27)
    groups = [  # (orig vertex ids, [strip index lists])
        ([10, 11, 12, 13], [[0, 1, 2], [0, 2, 3]]),
        ([20, 21, 22], [[0, 1, 2], [2, 1, 0]]),
    ]
    body = bytearray()
    heads = []
    nsg = len(groups)
    pos = nsg * sg_size           # payload start relative to first group; recomputed per group below
    payloads = []
    for gi, (vids, strips) in enumerate(groups):
        go = gi * sg_size
        verts = b"".join(struct.pack("<3BBH3B", 0, 0, 0, 1, v, 0, 0, 0) for v in vids)
        flat = [i for s in strips for i in s]
        idx = struct.pack("<%dH" % len(flat), *flat)
        vo = pos - go
        io = vo + len(verts)
        so = io + len(idx)
        strip_b = b""
        off = 0
        for s in strips:
            h = struct.pack("<iiiihBii", len(s), off, len(vids), 0, 1, 1, 0, 0)
            if extended:
                h += struct.pack("<ii", 0, 0)
            assert len(h) == st_size
            strip_b += h
            off += len(s)
        h = struct.pack("<6iB", len(vids), vo, len(flat), io, len(strips), so, 0)
        if extended:
            h += struct.pack("<ii", 0, 0)
        assert len(h) == sg_size
        heads.append(h)
        blob = verts + idx + strip_b
        payloads.append(blob)
        pos += len(blob)
    sg_block = b"".join(heads) + b"".join(payloads)
    mesh_hdr = struct.pack("<iiB", nsg, 9, 0)
    lod_hdr = struct.pack("<iif", 1, 12, 0.0)
    model_hdr = struct.pack("<ii", 1, 8)
    bp_hdr = struct.pack("<ii", 1, 8)
    # layout: file header(36) | bodypart(8) | model(8) | lod(12) | mesh(9) | strip groups
    # offsets: bodypart->model 8, model->lod 8, lod->mesh 12, mesh->groups 9
    hdr = struct.pack("<iiHHiiiiii", 7, 0, 0, 0, 0, 0, 1, 0, 1, 36)
    return hdr + bp_hdr + model_hdr + lod_hdr + mesh_hdr + sg_block


@pytest.mark.parametrize("extended", [False, True])
def test_vtx_strip_group_layouts(tmp_path, extended):
    p = tmp_path / "t.dx90.vtx"
    p.write_bytes(_build_vtx(extended))
    res = mdl._read_vtx_lod0(str(p))
    groups = res[0][0][0]
    assert groups == [[(10, 11, 12), (10, 12, 13)], [(20, 21, 22), (22, 21, 20)]]


def test_vtx_layout_detection_rejects_garbage(tmp_path):
    p = tmp_path / "bad.dx90.vtx"
    data = bytearray(_build_vtx(False))
    data[-40:] = b"\xff" * 40            # corrupt strip headers -> neither layout validates
    p.write_bytes(bytes(data))
    with pytest.raises(mdl.MdlError):
        mdl._read_vtx_lod0(str(p))


# --------------------------------------------------------------------------- SMD winding / weights
def _smd_file_order_agreement(text):
    """(agree, disagree): right-handed face normal of the corners in FILE order vs stored vertex normals."""
    lines = text.split("\n")
    i = lines.index("triangles") + 1
    ag = dis = 0
    while lines[i] != "end":
        vs = [lines[i + 1 + k].split() for k in range(3)]
        P = [tuple(map(float, v[1:4])) for v in vs]
        N = [tuple(map(float, v[4:7])) for v in vs]
        a = [P[1][j] - P[0][j] for j in range(3)]
        b = [P[2][j] - P[0][j] for j in range(3)]
        n = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
        d = sum(n[j] * sum(N[k][j] for k in range(3)) for j in range(3))
        ag += d > 0
        dis += d < 0
        i += 4
    return ag, dis


def _quad_scene():
    from source2_tools.core.scene import Material, Mesh
    m = Mesh(name="q", positions=[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], faces=[(0, 1, 2, 3)],
             face_materials=[0], normals=[(0, 0, 1)] * 4, uvs=[(0, 0), (1, 0), (1, 1), (0, 1)],
             weights=[[(0, 1.0)]] * 4)
    return Scene(skeleton=Skeleton([Bone("root", -1, (0, 0, 0), (0, 0, 0, 1))]), meshes=[m],
                 materials=[Material("mat", "materials/mat.vmt")])


def test_smd_triangle_winding_matches_vertex_normals():
    sc = _quad_scene()
    text = smd.format_smd(sc)
    assert _smd_file_order_agreement(text) == (2, 0)
    back = smd.parse_smd(text)
    f = back.meshes[0].faces
    assert len(f) == 2 and f[0] == (0, 1, 2)              # scene order preserved (CCW, +Z normal)
    p = back.meshes[0].positions
    a = [p[f[0][1]][i] - p[f[0][0]][i] for i in range(3)]
    b = [p[f[0][2]][i] - p[f[0][0]][i] for i in range(3)]
    assert a[0] * b[1] - a[1] * b[0] > 0


@have_addon
def test_smd_winding_real_model_agrees_with_normals(scene):
    ag, dis = _smd_file_order_agreement(smd.format_smd(scene))
    assert ag > 50 * dis


def test_smd_weight_remainder_goes_to_parent_bone():
    text = ('version 1\nnodes\n0 "a" -1\n1 "b" 0\n2 "c" 0\nend\nskeleton\ntime 0\n'
            '0 0 0 0 0 0 0\n1 1 0 0 0 0 0\n2 0 1 0 0 0 0\nend\n'
            'triangles\nm\n'
            '2 0 0 0 0 0 1 0 0 1 1 0.25\n'          # bone 1 has 0.25 -> remainder 0.75 to parent bone 2
            '1 1 0 0 0 0 1 1 0 1 0 0.5\n'            # bone 0 has 0.5 -> remainder 0.5 to parent bone 1
            '0 0 1 0 0 0 1 0 1 0\nend\n')            # no links -> parent 0 fully
    w = smd.parse_smd(text).meshes[0].weights
    assert dict(w[0]) == pytest.approx({1: 0.25, 2: 0.75})
    assert dict(w[1]) == pytest.approx({0: 0.5, 1: 0.5})
    assert dict(w[2]) == pytest.approx({0: 1.0})
