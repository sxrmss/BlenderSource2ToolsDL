"""Tests for source2_tools.core.formats.dmx / dmx_model (run with: python -m pytest tests/test_dmx.py)."""
import os
import subprocess
import time

import pytest

from source2_tools.core import scene as S
from source2_tools.core.formats import dmx, dmx_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NECRO = os.path.join(ROOT, "assets", "graves_original", "models", "heroes_wip", "necro")
BODY = os.path.join(NECRO, "necro_necro.dmx")
DMXCONVERT_DIR = r"C:\Program Files (x86)\Steam\steamapps\common\Counter-Strike Global Offensive\game\bin\win64"
DMXCONVERT = os.path.join(DMXCONVERT_DIR, "dmxconvert.exe")

need_body = pytest.mark.skipif(not os.path.exists(BODY), reason="necro_necro.dmx not available")
need_convert = pytest.mark.skipif(not os.path.exists(DMXCONVERT), reason="dmxconvert.exe not available")


def dmxconvert(src, dst, enc="keyvalues2"):
    r = subprocess.run([DMXCONVERT, "-i", src, "-o", dst, "-oe", enc], cwd=DMXCONVERT_DIR,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=300)
    assert os.path.exists(dst), r.stdout
    assert "Successfully" in r.stdout, r.stdout


# --------------------------------------------------------------------------- synthetic scene
def make_scene():
    sc = S.Scene()
    sc.skeleton.bones = [
        S.Bone("root", -1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        S.Bone("child", 0, (0.0, 0.0, 10.0), (0.0, 0.0, 0.0, 1.0)),
    ]
    sc.materials = [S.Material("tri_mat", "models/test/materials/tri_mat.vmat")]
    m = S.Mesh("tri")
    m.positions = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 0.0, 10.0)]
    m.faces = [(0, 1, 2)]
    m.face_materials = [0]
    m.normals = [(0.0, -1.0, 0.0)] * 3
    m.uvs = [(0.0, 0.25), (1.0, 0.25), (0.0, 0.75)]
    m.weights = [[(0, 1.0)], [(0, 0.5), (1, 0.5)], [(1, 1.0)]]
    sc.meshes.append(m)
    return sc


def test_scene_roundtrip_binary_and_kv2(tmp_path):
    sc = make_scene()
    for enc in ("binary", "keyvalues2"):
        p = str(tmp_path / ("tri_%s.dmx" % enc))
        dmx_model.save_scene(sc, p, encoding=enc)
        out = dmx_model.load_scene(p)
        assert out.validate() == []
        assert [(b.name, b.parent) for b in out.skeleton.bones] == [("root", -1), ("child", 0)]
        assert out.skeleton.bones[1].position == (0.0, 0.0, 10.0)
        assert len(out.meshes) == 1
        a, b = sc.meshes[0], out.meshes[0]
        assert b.name == "tri"
        assert b.positions == a.positions and b.faces == a.faces and b.normals == a.normals
        assert b.uvs == a.uvs                        # v flip is symmetric
        assert b.weights == a.weights
        assert b.face_materials == [0]
        assert out.materials[0].path == "models/test/materials/tri_mat.vmat"
        assert out.materials[0].name == "tri_mat"


def test_uv_flip_written_like_source2viewer(tmp_path):
    p = str(tmp_path / "t.dmx")
    dmx_model.save_scene(make_scene(), p)
    root = dmx.load(p)
    vd = [e for e in dmx.collect_elements(root) if e.type == "DmeVertexData"][0]
    assert vd["flipVCoordinates"] is False
    assert vd["texcoord$0"][0] == (0.0, 0.75)          # v_scene 0.25 -> 1 - 0.25
    assert vd["jointCount"] == 4
    assert len(vd["blendweights$0"]) == 3 * 4
    assert vd["blendindices$0"][4:8] == [0, 1, 0, 0]


def test_flip_flag_true_keeps_v(tmp_path):
    p = str(tmp_path / "t.dmx")
    dmx_model.save_scene(make_scene(), p)
    root = dmx.load(p)
    vd = [e for e in dmx.collect_elements(root) if e.type == "DmeVertexData"][0]
    vd.set("flipVCoordinates", "bool", True)
    dmx.save(root, p, "binary")
    assert dmx_model.load_scene(p).meshes[0].uvs[0] == (0.0, 0.75)


def test_prune_more_than_four_weights(tmp_path):
    sc = make_scene()
    sc.skeleton.bones += [S.Bone("b%d" % i, 0) for i in range(4)]
    sc.meshes[0].weights[0] = [(0, 0.1), (1, 0.2), (2, 0.3), (3, 0.25), (4, 0.15), (5, 0.0)]
    p = str(tmp_path / "w.dmx")
    dmx_model.save_scene(sc, p)
    w = dmx_model.load_scene(p).meshes[0].weights[0]
    assert len(w) == 4
    assert abs(sum(x for _b, x in w) - 1.0) < 1e-5
    assert {b for b, _x in w} == {1, 2, 3, 4}           # 0.1 and 0.0 dropped


def test_rigid_mesh_bound_to_bone(tmp_path):
    sc = make_scene()
    sc.meshes[0].weights = []
    sc.meshes[0].parent_bone = 1
    p = str(tmp_path / "r.dmx")
    dmx_model.save_scene(sc, p)
    out = dmx_model.load_scene(p).meshes[0]
    assert all(w == [(1, 1.0)] for w in out.weights)


def test_multi_material_facesets(tmp_path):
    sc = make_scene()
    sc.materials.append(S.Material("second"))
    m = sc.meshes[0]
    m.positions.append((10.0, 0.0, 10.0))
    m.weights.append([(1, 1.0)])
    m.faces = [(0, 1, 2), (1, 3, 2)]
    m.face_materials = [0, 1]
    m.normals = [(0.0, -1.0, 0.0)] * 6
    m.uvs = [(0.0, 0.0)] * 6
    root = dmx_model.scene_to_dmx(sc, "x")
    fsets = [e for e in dmx.collect_elements(root) if e.type == "DmeFaceSet"]
    assert len(fsets) == 2
    assert fsets[0]["faces"] == [0, 1, 2, -1] and fsets[1]["faces"] == [3, 4, 5, -1]
    p = str(tmp_path / "m.dmx")
    dmx_model.save_scene(sc, p)
    out = dmx_model.load_scene(p)
    assert [mm.name for mm in out.materials] == ["tri_mat", "second"]
    assert out.meshes[0].face_materials == [0, 1]
    assert out.materials[1].path == "second"             # path falls back to the name


# --------------------------------------------------------------------------- generic dmx
def test_generic_all_types_roundtrip(tmp_path):
    root = dmx.Element("DmElement", "root")
    child = dmx.Element("DmeThing", "child")
    root.set("child", "element", child).set("none", "element", None)
    root.set("list", "element_array", [child, None, child])
    child.set("i", "int", -5).set("f", "float", 0.5).set("b", "bool", True).set("s", "string", 'he said "hi"\\')
    child.set("bin", "binary", b"\x00\x01\xff").set("t", "time", 1.5).set("c", "color", (1, 2, 3, 255))
    child.set("v2", "vector2", (1.0, 2.0)).set("v3", "vector3", (1.0, 2.0, 3.0)).set("v4", "vector4", (1.0, 2.0, 3.0, 4.0))
    child.set("qa", "qangle", (10.0, 20.0, 30.0)).set("q", "quaternion", (0.0, 0.0, 0.0, 1.0))
    child.set("m", "matrix", tuple(float(i) for i in range(16))).set("u64", "uint64", 2 ** 40).set("u8", "uint8", 200)
    child.set("ia", "int_array", [1, 2, 3]).set("fa", "float_array", [0.25, 0.5]).set("ba", "bool_array", [True, False])
    child.set("sa", "string_array", ["a", "b c"]).set("v3a", "vector3_array", [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)])
    child.set("v2a", "vector2_array", [(0.5, 0.25)]).set("ca", "color_array", [(1, 2, 3, 4)])
    child.set("ta", "time_array", [0.5, 1.0]).set("u8a", "uint8_array", [1, 2]).set("u64a", "uint64_array", [7])
    child.set("empty", "int_array", []).set("bina", "binary_array", [b"ab", b""])
    child.set("ma", "matrix_array", [tuple(float(i) for i in range(16))])
    for enc in ("binary", "keyvalues2"):
        p = str(tmp_path / ("g_%s.dmx" % enc))
        dmx.save(root, p, encoding=enc)
        back = dmx.load(p)
        assert dmx.structure_equal(root, back), enc
        assert back["child"]["s"] == 'he said "hi"\\'
        # idempotent second pass
        dmx.save(back, p + "2", encoding=enc)
        assert dmx.structure_equal(root, dmx.load(p + "2"))


def test_header_info(tmp_path):
    root = dmx.Element("DmElement", "root")
    p = str(tmp_path / "h.dmx")
    dmx.save(root, p, "binary", "model", 22)
    assert dmx.load_with_header(p)[1] == ("binary", 9, "model", 22)
    dmx.save(root, p, "keyvalues2", "model", 22)
    assert dmx.load_with_header(p)[1] == ("keyvalues2", 1, "model", 22)


# --------------------------------------------------------------------------- real files
@need_body
def test_read_necro_body():
    t = time.time()
    sc = dmx_model.load_scene(BODY)
    elapsed = time.time() - t
    assert elapsed < 10.0
    root = dmx.load(BODY)
    joints = [e for e in root["model"]["jointList"] if e.type == "DmeJoint"]
    assert len(sc.skeleton.bones) == len(joints) == 196
    assert sc.skeleton.bones[0].name == "root_motion" and sc.skeleton.bones[0].parent == -1
    assert sc.validate() == []
    assert len(sc.meshes) == 8
    total_v = 0
    for m in sc.meshes:
        nv = len(m.positions)
        total_v += nv
        assert 100 < nv < 100000
        assert len(m.weights) == nv and len(m.uvs) == m.corner_count() == len(m.normals)
        assert all(-0.1 <= u <= 1.1 and -0.1 <= v <= 1.1 for u, v in m.uvs)
        for w in m.weights[:: max(1, nv // 500)]:
            assert 1 <= len(w) <= 4
            assert abs(sum(x for _b, x in w) - 1.0) < 1e-3
        # positions are Z-up inches: a ~6 ft character
        zs = [p[2] for p in m.positions]
        assert -5.0 < min(zs) and max(zs) < 120.0
    assert total_v > 40000
    assert sc.materials[0].path.startswith("models/heroes_wip/necro/materials/")


@need_body
def test_read_other_necro_files():
    for name in ("necro_head3.dmx", "necro_hull.dmx", "necro_run_n.dmx", "necro_necro_weapon_model1.dmx"):
        p = os.path.join(NECRO, name)
        if not os.path.exists(p):
            continue
        sc = dmx_model.load_scene(p)
        assert sc.validate() == []
        if name == "necro_run_n.dmx":
            assert len(sc.skeleton.bones) == 196 and not sc.meshes     # animation file: skeleton only
        if name == "necro_hull.dmx":
            assert len(sc.meshes) == 1 and not sc.skeleton.bones


@need_body
def test_necro_body_roundtrip_binary_and_kv2(tmp_path):
    sc = dmx_model.load_scene(BODY)
    p = str(tmp_path / "body.dmx")
    t = time.time()
    dmx_model.save_scene(sc, p, "binary")
    assert time.time() - t < 10.0
    sc2 = dmx_model.load_scene(p)
    assert sc2.skeleton.bones == sc.skeleton.bones
    for a, b in zip(sc.meshes, sc2.meshes):
        assert (a.positions, a.faces, a.normals, a.uvs, a.weights, a.face_materials) == \
               (b.positions, b.faces, b.normals, b.uvs, b.weights, b.face_materials)
    # generic element level: read -> write -> read equal
    root = dmx.load(BODY)
    q = str(tmp_path / "raw.dmx")
    dmx.save(root, q, "binary")
    assert dmx.structure_equal(root, dmx.load(q))
    head = dmx.load(os.path.join(NECRO, "necro_head3.dmx"))
    k = str(tmp_path / "head.kv2.dmx")
    dmx.save(head, k, "keyvalues2")
    assert dmx.structure_equal(head, dmx.load(k), tol=1e-6)


@need_body
@need_convert
def test_dmxconvert_accepts_written_files_and_matches_structure(tmp_path):
    sc = dmx_model.load_scene(BODY)
    outb = str(tmp_path / "out_bin.dmx")
    outk = str(tmp_path / "out_kv2.dmx")
    dmx_model.save_scene(sc, outb, "binary")
    dmx_model.save_scene(sc, outk, "keyvalues2")
    ref_kv2 = str(tmp_path / "ref.kv2.dmx")
    dmxconvert(BODY, ref_kv2)
    for src in (outb, outk):
        dst = src + ".conv.dmx"
        dmxconvert(src, dst)
        a, b = dmx.load(ref_kv2), dmx.load(dst)
        ja = [e for e in a["model"]["jointList"]]
        jb = [e for e in b["model"]["jointList"]]
        assert [e.type for e in ja] == [e.type for e in jb]
        assert [e.name for e in ja if e.type == "DmeJoint"] == [e.name for e in jb if e.type == "DmeJoint"]
        va = [e for e in dmx.collect_elements(a) if e.type == "DmeVertexData"]
        vb = [e for e in dmx.collect_elements(b) if e.type == "DmeVertexData"]
        assert len(va) == len(vb)
        for x, y in zip(va, vb):
            assert len(x["position$0"]) == len(y["position$0"])
            assert x["jointCount"] == y["jointCount"] == 4
            for stream in ("position$0", "normal$0", "texcoord$0", "blendindices$0", "blendweights$0"):
                assert stream in y["vertexFormat"]


@need_convert
def test_dmxconvert_reads_synthetic(tmp_path):
    for enc in ("binary", "keyvalues2"):
        p = str(tmp_path / ("s_%s.dmx" % enc))
        dmx_model.save_scene(make_scene(), p, enc)
        dmxconvert(p, p + ".out.dmx", "keyvalues2" if enc == "binary" else "binary")


@need_body
@need_convert
def test_binary_reader_matches_dmxconvert_kv2(tmp_path):
    """Cross-check the binary reader against Valve's own conversion of the same files."""
    for name in ("necro_hull.dmx", "necro_head3.dmx"):
        src = os.path.join(NECRO, name)
        dst = str(tmp_path / (name + ".kv2"))
        dmxconvert(src, dst)
        assert dmx.structure_equal(dmx.load(src), dmx.load(dst), tol=1e-5)


def test_python39_syntax():
    import ast
    base = os.path.join(ROOT, "source2_tools", "core", "formats")
    for fn in ("dmx.py", "dmx_model.py"):
        with open(os.path.join(base, fn), encoding="utf-8") as fh:
            ast.parse(fh.read(), feature_version=(3, 9))


def test_extra_uv_streams_numbered_without_gaps(tmp_path):
    sc = make_scene()
    m = sc.meshes[0]
    m.extra_uvs = {"skipped": [], "a": [(0.1, 0.2)] * 3, "b": [(0.3, 0.4)] * 3}   # first has wrong length
    p = str(tmp_path / "uv.dmx")
    dmx_model.save_scene(sc, p, encoding="keyvalues2")
    out = dmx_model.load_scene(p).meshes[0]
    assert list(out.extra_uvs) == ["texcoord$1", "texcoord$2"]
    assert out.extra_uvs["texcoord$1"][0] == pytest.approx((0.1, 0.2))
    assert out.extra_uvs["texcoord$2"][0] == pytest.approx((0.3, 0.4))
