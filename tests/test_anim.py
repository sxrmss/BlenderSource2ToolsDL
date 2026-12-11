"""Animation readers: glTF/GLB (built in the test), DMX AnimFile (decompiled Graves clip) and the cache/list logic."""
import json
import math
import os
import struct

import pytest

from source2_tools.core.formats import dmx_anim, gltf
from source2_tools.core.pipeline import anim_export

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NECRO = os.path.join(ROOT, "assets", "graves_original", "models", "heroes_wip", "necro")
RUN_N = os.path.join(NECRO, "necro_run_n.dmx")


def _pad(b, ch=b"\x00"):
    return b + ch * ((4 - len(b) % 4) % 4)


def build_glb(extra_nodes=True):
    """container 'model' -> root_motion -> pelvis -> spine, animation 'clip' (LINEAR), 'step' and 'cubic'."""
    blob = bytearray()
    views, accs = [], []

    def add(data, ctype, atype, count, **kw):
        off = len(blob)
        blob.extend(_pad(data))
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data)})
        acc = {"bufferView": len(views) - 1, "componentType": ctype, "count": count, "type": atype}
        acc.update(kw)
        accs.append(acc)
        return len(accs) - 1

    times = add(struct.pack("<3f", 0.0, 0.5, 1.0), 5126, "SCALAR", 3)
    # root_motion translation (meters, y-up): moves +1 m along gltf z (= Source x forward) in 1 s
    root_t = add(struct.pack("<9f", 0, 0, 0, 0, 0, 0.5, 0, 0, 1.0), 5126, "VEC3", 3)
    # pelvis rotation: 0 -> 90deg about +x at t=1, as NORMALIZED int16
    s = math.sin(math.pi / 4)
    q = [(0, 0, 0, 1), (s / 2, 0, 0, math.sqrt(1 - s * s / 4)), (s, 0, 0, s)]
    q16 = struct.pack("<12h", *[int(round(c * 32767)) for v in q for c in v])
    pel_r = add(q16, 5122, "VEC4", 3, normalized=True)
    # spine translation via SPARSE accessor: base zeros, frame 1 = (0, 0.1, 0)
    sp_ind = struct.pack("<H", 1)
    sp_val = struct.pack("<3f", 0, 0.1, 0)
    views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": 2})
    blob.extend(_pad(sp_ind))
    views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": 12})
    blob.extend(_pad(sp_val))
    accs.append({"componentType": 5126, "count": 3, "type": "VEC3",
                 "sparse": {"count": 1, "indices": {"bufferView": len(views) - 2, "componentType": 5123},
                            "values": {"bufferView": len(views) - 1}}})
    spine_t = len(accs) - 1
    # step sampler: pelvis translation
    step_t = add(struct.pack("<9f", 1, 0, 0, 2, 0, 0, 3, 0, 0), 5126, "VEC3", 3)
    # cubic spline spine rotation (2 keys, zero tangents, identity -> 90 deg z)
    c = math.sqrt(0.5)
    cs_times = add(struct.pack("<2f", 0.0, 1.0), 5126, "SCALAR", 2)
    z = (0, 0, 0, 0)
    cs_vals = add(struct.pack("<24f", *(z + (0, 0, 0, 1) + z + z + (0, 0, c, c) + z)), 5126, "VEC4", 6)
    nodes = [
        {"name": "model", "children": [1]},
        {"name": "root_motion", "children": [2], "rotation": [0, 0, 0, 1]},
        {"name": "pelvis", "translation": [0, 1.0, 0], "children": [3]},
        {"name": "spine", "translation": [0, 0.5, 0]},
    ]
    anims = [
        {"name": "clip",
         "samplers": [{"input": times, "output": root_t}, {"input": times, "output": pel_r},
                      {"input": times, "output": spine_t}],
         "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}},
                      {"sampler": 1, "target": {"node": 2, "path": "rotation"}},
                      {"sampler": 2, "target": {"node": 3, "path": "translation"}}]},
        {"name": "step",
         "samplers": [{"input": times, "output": step_t, "interpolation": "STEP"}],
         "channels": [{"sampler": 0, "target": {"node": 2, "path": "translation"}}]},
        {"name": "cubic",
         "samplers": [{"input": cs_times, "output": cs_vals, "interpolation": "CUBICSPLINE"}],
         "channels": [{"sampler": 0, "target": {"node": 3, "path": "rotation"}}]},
    ]
    js = {"asset": {"version": "2.0"}, "nodes": nodes, "scenes": [{"nodes": [0]}], "animations": anims,
          "accessors": accs, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    jb = _pad(json.dumps(js).encode("utf-8"), b" ")
    bb = _pad(bytes(blob))
    total = 12 + 8 + len(jb) + 8 + len(bb)
    return (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<II", len(jb), 0x4E4F534A) + jb
            + struct.pack("<II", len(bb), 0x004E4942) + bb)


@pytest.fixture
def glb_path(tmp_path):
    p = tmp_path / "t.glb"
    p.write_bytes(build_glb())
    return str(p)


def test_glb_skeleton_and_conversion(glb_path):
    sk, n2b = gltf.load_skeleton(glb_path)
    assert [b.name for b in sk.bones] == ["root_motion", "pelvis", "spine"]  # container node dropped
    assert [b.parent for b in sk.bones] == [-1, 0, 1]
    # root: C^-1 applied (left multiplication) -> (0.5, 0.5, 0.5, 0.5) like the Source bind pose
    assert all(abs(a - 0.5) < 1e-6 for a in sk.bones[0].rotation)
    # child: translation meters -> inches, no axis change
    assert sk.bones[1].position == pytest.approx((0, 1.0 / 0.0254, 0), abs=1e-4)


def test_glb_animation_sampling(glb_path):
    anims = gltf.load_animations(glb_path, names=["clip"], fps=4.0)
    assert len(anims) == 1
    a = anims[0]
    assert a.name == "clip" and a.duration == 1.0 and len(a.frames) == 5
    assert a.bones == ["root_motion", "pelvis", "spine"]
    # root translation (0,0,1 m gltf) at t=1: gltf z -> source x, in inches
    p, _q = a.frames[4].transforms[0]
    assert p == pytest.approx((1.0 / 0.0254, 0, 0), abs=1e-3)
    p2, _ = a.frames[2].transforms[0]  # t=0.5 -> 0.5 m
    assert p2[0] == pytest.approx(0.5 / 0.0254, abs=1e-3)
    # pelvis rotation: normalized int16 decoded, slerped, 90 deg about x at t=1
    _p, q = a.frames[4].transforms[1]
    assert q == pytest.approx((math.sin(math.pi / 4), 0, 0, math.cos(math.pi / 4)), abs=1e-3)
    _p, qm = a.frames[2].transforms[1]
    assert qm[0] == pytest.approx(math.sin(math.pi / 4) / 2, abs=2e-3)  # the middle key itself
    # sparse accessor: only the middle key differs
    ps, _ = a.frames[2].transforms[2]
    assert ps == pytest.approx((0, 0.1 / 0.0254, 0), abs=1e-3)
    ps0, _ = a.frames[0].transforms[2]
    assert ps0 == pytest.approx((0, 0, 0), abs=1e-6)


def test_glb_step_and_cubic(glb_path):
    st = gltf.load_animations(glb_path, names=["step"], fps=4.0)[0]
    assert st.frames[1].transforms[1][0][0] == pytest.approx(1 / 0.0254, abs=1e-3)  # still key 0 at t=0.25
    assert st.frames[2].transforms[1][0][0] == pytest.approx(2 / 0.0254, abs=1e-3)  # key 1 at t=0.5
    cu = gltf.load_animations(glb_path, names=["cubic"], fps=4.0)[0]
    # hermite with zero tangents at u=0.5 -> halfway between identity and 90 deg z (normalized)
    q = cu.frames[2].transforms[2][1]
    ang = 2 * math.atan2(q[2], q[3])
    assert ang == pytest.approx(math.pi / 4, abs=0.02)
    assert abs(sum(c * c for c in q) - 1.0) < 1e-6


def test_glb_names_and_filter(glb_path):
    g = gltf.Gltf.load(glb_path)
    assert g.animation_names() == ["clip", "step", "cubic"]
    assert [a.name for a in gltf.load_animations(g)] == ["clip", "step", "cubic"]
    assert gltf.load_animations(g, names=["nope"]) == []


@pytest.mark.skipif(not os.path.isfile(RUN_N), reason="decompiled Graves not present")
def test_dmx_anim_run_n():
    a = dmx_anim.load_animations(RUN_N)[0]
    assert a.name == "necro_run_n" and a.fps == 30.0 and len(a.frames) == 17
    assert len(a.bones) == 196 and a.bones[0] == "root_motion"
    assert a.bone_index("pelvis") >= 0 and a.parents[a.bone_index("pelvis")] == a.bone_index("root_motion")
    tr = a.tracks()
    assert "pelvis" in tr and len(tr["pelvis"]) == 17
    p, q = tr["root_motion"][0]
    assert q == pytest.approx((0.5001602, 0.4999466, 0.4999466, 0.4999466), abs=1e-5)
    # pelvis height ~ 51-56 inches while running
    assert all(45 < t[0][1] < 60 for t in tr["pelvis"])
    assert all(abs(sum(c * c for c in t[1]) - 1.0) < 1e-5 for t in tr["pelvis"])


@pytest.mark.slow
@pytest.mark.skipif(not os.path.isfile(RUN_N), reason="decompiled Graves not present")
def test_gltf_export_matches_dmx(tmp_path):
    """The Source2Viewer glb of 'run_n' equals the decompiled DMX of the same clip (needs Deadlock + S2V)."""
    from source2_tools.core.pipeline import paths
    st = paths.Settings()
    if not st.deadlock_root() or not st.source2viewer():
        pytest.skip("Deadlock / Source2Viewer-CLI not found")
    ws = str(tmp_path)
    os.makedirs(os.path.join(ws, "necro"))
    anim_export_dir = os.path.join(ws, "necro", "decompiled")
    import shutil
    shutil.copytree(NECRO, os.path.join(anim_export_dir, "models", "heroes_wip", "necro"),
                    ignore=shutil.ignore_patterns("clips", "dmx"))
    a = anim_export.load_clip("necro", "dmx/run_n", ws)
    d = dmx_anim.load_animations(RUN_N)[0]
    assert len(a.frames) == len(d.frames)
    for fi in range(len(d.frames)):
        for bn in ("root_motion", "pelvis", "spine_2", "leg_upper_L", "ankle_R", "hand_R"):
            pa, qa = a.frames[fi].transforms[a.bone_index(bn)]
            pd, qd = d.frames[fi].transforms[d.bone_index(bn)]
            assert max(abs(x - y) for x, y in zip(pa, pd)) < 0.01
            dot = abs(sum(x * y for x, y in zip(qa, qd)))
            assert dot > 0.99999


def test_list_clips_cache_roundtrip(tmp_path):
    ws = str(tmp_path)
    d = anim_export.anims_dir("hero_necro", ws)
    os.makedirs(d)
    rows = [{"name": "run_n", "kind": "nm", "export_name": "run_n", "gltf_name": "models/x/clips/run_n"},
            {"name": "fire.vnmclip+non_additive", "kind": "nm", "export_name": "", "gltf_name": ""},
            {"name": "dmx/idle", "kind": "dmx", "export_name": "idle", "gltf_name": "idle"}]
    with open(os.path.join(d, "clips.json"), "w") as f:
        json.dump(rows, f)
    got = anim_export.list_clips("necro", ws)
    assert [c.name for c in got] == ["run_n", "dmx/idle"]
    assert anim_export.clip_cache_path("necro", "dmx/idle", ws).endswith(
        os.path.join("necro", "anims", "composed", "dmx_idle.glb"))


def test_clip_with_the_same_name_twice(tmp_path):
    ws = str(tmp_path)
    d = anim_export.anims_dir("necro", ws)
    os.makedirs(d)
    rows = [{"name": "dmx/" + n, "kind": "dmx", "export_name": n, "gltf_name": n} for n in ("idle", "ui_shop")]
    rows.append({"name": "ui_shop", "kind": "nm", "export_name": "ui_shop", "gltf_name": "models/x/clips/ui_shop"})
    with open(os.path.join(d, "clips.json"), "w") as f:
        json.dump(rows, f)
    found = [anim_export._find_clip("necro", n, ws).name for n in ("ui_shop", "dmx/ui_shop", "idle")]
    assert found == ["ui_shop", "dmx/ui_shop", "dmx/idle"]


def test_versioned_hero_folder(tmp_path):
    base = tmp_path / "archer/decompiled/models/staging/archer_v3"
    base.mkdir(parents=True)
    (base / "archer.vmdl").touch()
    assert anim_export.model_path("archer", str(tmp_path)) == "models/staging/archer_v3/archer.vmdl_c"


def test_playable_animations(glb_path):
    g = gltf.Gltf.load(glb_path)
    g.js["animations"].append({"name": "effects_only", "samplers": [{"input": 0, "output": 0}],
                               "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]})
    g.js["animations"].append({"name": "scale_only", "samplers": [{"input": 0, "output": 0}],
                               "channels": [{"sampler": 0, "target": {"node": 2, "path": "scale"}}]})
    assert anim_export.playable_animations(g) == {"clip", "step", "cubic"}


def test_unplayable_clips_hidden(tmp_path):
    ws = str(tmp_path)
    d = anim_export.anims_dir("necro", ws)
    os.makedirs(d)
    rows = [{"name": n, "kind": "nm", "export_name": n, "gltf_name": "models/x/clips/" + n}
            for n in ("run_n", "shoot_idle", "idle")]
    with open(os.path.join(d, "clips.json"), "w") as f:
        json.dump(rows, f)
    assert not anim_export.clips_probed("necro", ws)
    anim_export.mark_unplayable("hero_necro", ["shoot_idle"], ws)
    assert [c.name for c in anim_export.list_clips("necro", ws)] == ["run_n", "idle"]
    assert anim_export.unplayable_clips("necro", ws) == {"shoot_idle"}
    assert not anim_export.clips_probed("necro", ws)
