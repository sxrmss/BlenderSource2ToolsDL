"""What Build looks over before the mod goes into the game."""
import math

import pytest

from source2_tools.core import checks as C
from source2_tools.core import scene as S
from source2_tools.core.formats.gltf import NamedAnimation
from source2_tools.core.proportions import Twin

ID = (0.0, 0.0, 0.0, 1.0)
BONES = [("root", -1, (0, 0, 0)), ("pelvis", 0, (0, 0, 40)), ("head", 1, (0, 0, 25)), ("leg_upper_L", 1, (0, 5, -2)),
         ("leg_upper_R", 1, (0, -5, -2)), ("hand_L", 1, (0, 20, 5)), ("hand_R", 1, (0, -20, 5))]


def skeleton():
    return S.Skeleton([S.Bone(n, p, pos) for n, p, pos in BONES])


def clip(turn=ID, move=(0.0, 0.0, 0.0), spin=0.0, n=20):
    a = NamedAnimation(name="a", fps=30.0, bones=[b[0] for b in BONES], parents=[b[1] for b in BONES])
    for k in range(n):
        h = math.radians(spin * k / n) / 2
        fr = S.AnimFrame()
        for i, (_n, _p, pos) in enumerate(BONES):
            fr.transforms[i] = (pos, ID)
        fr.transforms[1] = (tuple(x + y for x, y in zip(BONES[1][2], move)), S.quat_mul((0, 0, math.sin(h), math.cos(h)), turn))
        a.frames.append(fr)
    return a


def yaw(deg):
    return (0.0, 0.0, math.sin(math.radians(deg) / 2), math.cos(math.radians(deg) / 2))


def test_a_good_clip_passes():
    assert C.check_clip("x", clip(), clip()) == []
    assert C.check_clip("x", clip(yaw(40), (5, 5, -4)), clip()) == []


@pytest.mark.parametrize("made, says", [
    (clip((0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4))), "lies down"),
    (clip(move=(100, 0, 0)), "inches away"),
    (clip(move=(0, 0, -30)), "too low"),
    (clip(yaw(170)), "faces the other way")])
def test_a_bad_clip_is_noticed(made, says):
    got = C.check_clip("x", made, clip())
    assert len(got) == 1 and says in got[0]


def test_a_dance_that_turns_around_is_fine():
    assert C.check_clip("x", clip(spin=360), clip()) == []


def test_lying_is_fine_when_the_original_lies_too():
    lying = (0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4))
    assert C.check_clip("x", clip(lying), clip(lying)) == []


def mesh(weights, positions=None):
    n = len(weights)
    pos = positions or [(0.0, float(i), 40.0) for i in range(n)]
    return S.Mesh("m", positions=pos, faces=[(i, i + 1, i + 2) for i in range(0, n - 2)], normals=[], weights=weights,
                  face_materials=[0] * (n - 2))


def body(hands=True):
    w, p = [], []
    for bone, y in ((1, 0.0), (5, 20.0), (6, -20.0)):
        for k in range(8):
            w.append([(bone, 1.0)])
            p.append((0.1 * k, y, 40.0 + k))
    return S.Scene(skeleton=skeleton(), meshes=[mesh(w, p)])


def test_a_good_model_passes():
    assert C.check_model(body(), skeleton(), (), clip()) == []


def test_vertices_left_on_the_floor():
    sc = body()
    sc.meshes[0].weights[0] = [(0, 1.0)]
    assert "stay on the floor" in C.check_model(sc, skeleton())[0]


def test_backwards_model():
    sc = body()
    sc.meshes[0].positions = [(x, -y, z) for x, y, z in sc.meshes[0].positions]
    assert "backwards" in C.check_model(sc, skeleton())[0]


def test_torn_mesh():
    sc = S.Scene(skeleton=skeleton(), meshes=[mesh([[(1 + 4 * (i % 2), 1.0)] for i in range(40)],
                                                   [(0.01 * i, 0.0, 40.0) for i in range(40)])])
    idle = clip()
    for f in idle.frames:
        f.transforms[5] = ((60.0, 20.0, 5.0), ID)
    assert any("tears" in x and "hand_L" in x for x in C.check_model(sc, skeleton(), (), idle))


def test_twins_turn_with_their_hero_bone():
    sc = body()
    sc.skeleton.bones.append(S.Bone("head_fit", 1, (0, 0, 10)))
    turned = clip()
    turned.frames[0].transforms[2] = ((0, 0, 25), yaw(90))
    got = C._pose(sc, [Twin("head_fit", "head", (0, 0, 50), ID)], turned)
    assert got[-1][0] == pytest.approx((0, 0, 50)) and got[-1][1] == pytest.approx(yaw(90))


def test_one_finger_for_the_whole_hand():
    hero = skeleton()
    for f in ("index", "middle", "ring", "pinky"):
        hero.bones.append(S.Bone("finger_%s_0_L" % f, 5, (0, 4, 0)))
    sc = body()
    sc.skeleton = S.Skeleton(list(hero.bones))
    sc.meshes[0].weights[9] = [(8, 1.0)]
    assert "left hand" in C.check_model(sc, hero)[0]


def test_the_idle_to_try_a_model_on():
    assert C.pick_idle(["aim_idle", "run", "weapon_stand_idle", "crouch_idle", "stand_idle"]) == "stand_idle"
    assert C.pick_idle(["run"]) == ""
