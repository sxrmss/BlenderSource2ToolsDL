"""Replacing the hero's animation clips."""
import math
import os

import pytest

from source2_tools.core import scene as S
from source2_tools.core.formats import dmx_anim
from source2_tools.core.formats.gltf import NamedAnimation
from source2_tools.core.pipeline import clips, package, paths

ST = paths.Settings()
DEADLOCK, CS2 = ST.deadlock_root() or paths.find_deadlock(), ST.cs2_root() or paths.find_cs2()
S2V = os.path.join(os.path.dirname(os.path.dirname(__file__)), "source2_tools", "bin", "Source2Viewer-CLI.exe")
needs_tools = pytest.mark.skipif(not (DEADLOCK and CS2 and os.path.isfile(S2V)), reason="Deadlock / CS2 missing")
CLIP = "models/heroes_wip/necro/clips/"
ID = (0.0, 0.0, 0.0, 1.0)


def test_add_clip_types():
    text = 'x =\n{\n\tasset_warnings = { }\n\tassettypes =\n\t{\n\t\tvdata_asset = { m_Ext = "vdata" }\n\t}\n}\n'
    new = clips.add_clip_types(text)
    assert 'm_Ext = "vnmclip"' in new and new.index("vnmclip") < new.index("vdata_asset")
    assert clips.add_clip_types(new) == new
    with pytest.raises(clips.ClipError):
        clips.add_clip_types("nothing here")


def test_what_targets_follow():
    assert clips._follows("leg_L_IKTARGET") == "ankle_L"
    assert clips._follows("weaponHand_R") == "hand_R"
    assert clips._follows("weapon") == "" == clips._follows("hand_R")


def test_ik_targets_move_with_the_foot():
    def make(x):
        a = NamedAnimation(name="a", fps=30.0, bones=["root_motion", "ankle_L", "leg_L_IKTARGET"], parents=[-1, 0, 0])
        from source2_tools.core.scene import AnimFrame
        a.frames.append(AnimFrame({0: ((0, 0, 0), ID), 1: ((x, 0, 5), ID), 2: ((0, 1, 5), ID)}))
        return a
    old, new = make(0), make(7)
    clips.follow_targets(old, new)
    assert new.frames[0].transforms[2][0] == pytest.approx((7, 1, 5))


def test_resample_keeps_the_ends():
    track = [((float(i), 0.0, 0.0), ID) for i in range(5)]
    out = clips._resample(track, 9)
    assert len(out) == 9 and out[0][0][0] == 0 and out[-1][0][0] == 4 and out[4][0][0] == 2
    assert clips._resample([(None, ID)] * 3, 5) == [(None, ID)] * 5


def test_poses_fit_the_clips_root():
    side = (0.5, 0.5, 0.5, 0.5)                                      # how the root of a clip's DMX lies
    yaw = (0.0, 0.0, math.sin(0.4), math.cos(0.4))
    assert clips.root_turn(ID, ID) is None
    assert clips.root_turn(side, side) is None
    assert clips.root_turn(side, S.quat_mul(yaw, side)) is None      # turned by the animation
    for standing in (ID, yaw):
        turn = clips.root_turn(side, standing)
        assert S.quat_rotate(side, S.quat_rotate(turn, (1.0, 2.0, 64.0))) == pytest.approx((1.0, 2.0, 64.0))


def test_clips_ship_but_skeletons_do_not(tmp_path):
    f = tmp_path / "a"
    f.write_bytes(b"x")
    package.build_vpk({"models/a/clips/run.vnmclip_c": str(f)}, str(tmp_path / "pak03_dir.vpk"))
    with pytest.raises(package.PackageError):
        package.build_vpk({"models/a/a.vnmskel_c": str(f)}, str(tmp_path / "pak04_dir.vpk"))


@needs_tools
def test_rebuilt_clip_matches_the_games(tmp_path):
    src = clips.extract(DEADLOCK, CLIP + "weapon_run_n", str(tmp_path / "src"), S2V)
    old = src.animation()
    index = {b: i for i, b in enumerate(old.bones)}
    turn = (0.0, 0.0, math.sin(0.3), math.cos(0.3))
    track = [(None, S.quat_normalize(S.quat_mul(f.transforms[index["head"]][1], turn))) for f in old.frames]
    log = []
    out = clips.compile_clips(DEADLOCK, CS2, {CLIP + "weapon_run_n": {"head": track, "root_motion": [(None, turn)]}},
                              str(tmp_path / "work"), S2V, log.append)
    made = out[CLIP + "weapon_run_n.vnmclip_c"]
    from source2_tools.core.pipeline._run import run_tool
    run_tool([S2V, "-i", made, "-d", "-o", str(tmp_path / "back" / "clips")])      # the DMX lands in ../dmx
    back = next(os.path.join(d, f) for d, _s, fs in os.walk(tmp_path / "back") for f in fs if f.endswith(".dmx"))
    new = dmx_anim.load_animations(back)[0]
    where = {b: i for i, b in enumerate(new.bones)}
    assert len(new.frames) == len(old.frames)

    def angle(a, b):
        return 2 * math.degrees(math.acos(min(1.0, abs(sum(x * y for x, y in zip(a, b))))))

    for fo, fn in zip(old.frames, new.frames):
        for b in ("head", "hand_L", "ankle_R", "root_motion", "leg_L_IKTARGET"):
            (po, qo), (pn, qn) = fo.transforms[index[b]], fn.transforms[where[b]]
            assert math.dist(po, pn) < 0.5
            assert angle(qo, qn) == pytest.approx(math.degrees(0.6) if b == "head" else 0.0, abs=1.0), b
    assert any("TaggedSound" in x for x in log)


@needs_tools
def test_additive_clip_is_refused(tmp_path):
    src = clips.extract(DEADLOCK, CLIP + "flinch_back", str(tmp_path), S2V)
    with pytest.raises(clips.ClipError, match="layered"):
        clips.write(src, {}, str(tmp_path / "out"))


@needs_tools
def test_clips_the_game_never_plays():
    assert clips.is_played(DEADLOCK, CLIP + "out_of_combat_run_n")
    assert not clips.is_played(DEADLOCK, CLIP + "aim_weapon_run")


@needs_tools
def test_menu_clip_with_its_own_length(tmp_path):
    path = "models/heroes_wip/nurse/clips/ui_shop"
    out = clips.compile_clips(DEADLOCK, CS2, {path: {"head": [(None, ID)] * 60}}, str(tmp_path / "w"), S2V,
                              own_length={path})
    from source2_tools.core.pipeline._run import run_tool
    run_tool([S2V, "-i", out[path + ".vnmclip_c"], "-d", "-o", str(tmp_path / "back" / "clips")])
    back = next(os.path.join(d, f) for d, _s, fs in os.walk(tmp_path / "back") for f in fs if f.endswith(".dmx"))
    assert len(dmx_anim.load_animations(back)[0].frames) == 60


@needs_tools
@pytest.mark.parametrize("name", ["ui_shop", "out_of_combat_run_n"])
def test_a_loaded_clip_written_back_stands_where_it_did(tmp_path, name):
    from source2_tools.core.pipeline import anim_export
    path = "models/heroes_wip/nurse/clips/" + name
    src = clips.extract(DEADLOCK, path, str(tmp_path / "src"), S2V)
    for which in (name, "dmx/" + name):
        ws = str(tmp_path / "ws")
        try:
            got = anim_export.load_clip("nurse", which, ws, DEADLOCK, S2V)
        except Exception:                                            # the DMX ones need a decompiled hero
            if which == name:
                raise
            continue
        poses = {b: [f.transforms[i] for f in got.frames] for i, b in enumerate(got.bones)
                 if all(i in f.transforms for f in got.frames)}
        out = tmp_path / which.replace("/", "_")
        clips.write(src, poses, str(out))
        new = dmx_anim.load_animations(os.path.join(str(out), *src.doc.root["m_sourceFilename"].split("/")))[0]
        old, k = src.animation(), [b.lower() for b in new.bones].index("pelvis")
        for fo, fn in zip(old.frames, new.frames):
            a, b = clips._worlds(old, fo)[k][0], clips._worlds(new, fn)[k][0]
            assert abs(a[2] - b[2]) < 0.5, which                      # upright, at the same height
            if which == name:
                assert math.dist(a, b) < 0.5
