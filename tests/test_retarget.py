"""Animations made for the custom model, turned into the hero's."""
import math

import pytest

from source2_tools.core import scene as S
from source2_tools.core.formats.gltf import NamedAnimation
from source2_tools.core.retarget import retarget

ID = (0.0, 0.0, 0.0, 1.0)


def spin(axis, deg):
    h = math.radians(deg) / 2
    v = [0.0, 0.0, 0.0]
    v[axis] = math.sin(h)
    return (*v, math.cos(h))


HERO = S.Skeleton([S.Bone("root_motion", -1), S.Bone("pelvis", 0, (0, 0, 60), spin(0, 30)),
                   S.Bone("arm", 1, (0, 10, 0), spin(2, 45)), S.Bone("finger", 2, (5, 0, 0)),
                   S.Bone("weapon", 0, (20, 0, 50))])
FIT = S.Skeleton([S.Bone("root_motion", -1), S.Bone("pelvis", 0, (0, 0, 50), spin(0, 10)),
                  S.Bone("arm", 1, (0, 8, 0), spin(1, 70)), S.Bone("finger", 2, (4, 0, 0)),
                  S.Bone("weapon", 0, (20, 0, 50))])
REST = {"hips": ((0, 0, 40), spin(1, 20)), "upperarm": ((0, 8, 40), spin(2, 90))}
MAP = {"hips": "pelvis", "upperarm": "arm"}


def base(n=3):
    a = NamedAnimation(name="ui", fps=30.0, bones=[b.name for b in HERO.bones], parents=[b.parent for b in HERO.bones])
    a.frames = [S.AnimFrame({i: (b.position, b.rotation) for i, b in enumerate(HERO.bones)}) for _ in range(n)]
    return a


def world(a, k):
    from source2_tools.core.pipeline.clips import _worlds
    return dict(zip(a.bones, _worlds(a, a.frames[k])))


def same(a, b):
    return abs(sum(x * y for x, y in zip(a, b))) == pytest.approx(1.0, abs=1e-6)


def test_rest_gives_the_fitted_rest():
    out = retarget(REST, [REST] * 4, MAP, FIT, HERO, base(), scale=1.5)
    assert len(out.frames) == 4
    w, fit = world(out, 2), dict(zip([b.name for b in FIT.bones], FIT.world_transforms()))
    for b in ("pelvis", "arm", "finger"):
        assert same(w[b][1], fit[b][1]), b
    assert w["pelvis"][0] == pytest.approx((0, 0, 60))               # where the hero's is
    assert w["weapon"][0] == pytest.approx((20, 0, 50))              # not the model's: from the hero's clip


def test_bones_turn_like_the_models():
    d = spin(0, 80)
    moved = {"hips": ((0, 0, 30), REST["hips"][1]), "upperarm": (REST["upperarm"][0],
                                                                S.quat_mul(d, REST["upperarm"][1]))}
    out = retarget(REST, [REST, moved], MAP, FIT, HERO, base(), scale=1.5)
    a, b = world(out, 0), world(out, 1)
    for name in ("arm", "finger"):                                   # the finger goes along with the arm
        assert same(b[name][1], S.quat_mul(d, a[name][1])), name
    assert same(a["pelvis"][1], b["pelvis"][1])
    assert b["pelvis"][0][2] - a["pelvis"][0][2] == pytest.approx(-15)    # 10 down, on a model made 1.5x bigger


def test_model_turned_to_face_like_the_hero():
    d = spin(1, 60)
    t = spin(2, 90)
    moved = dict(REST, upperarm=(REST["upperarm"][0], S.quat_mul(d, REST["upperarm"][1])))
    out = retarget(REST, [REST, moved], MAP, FIT, HERO, base(), turn=t)
    want = S.quat_mul(S.quat_mul(t, d), S.quat_conj(t))
    assert same(world(out, 1)["arm"][1], S.quat_mul(want, world(out, 0)["arm"][1]))


def test_hidden_weapon():
    out = retarget(REST, [REST] * 2, MAP, FIT, HERO, base(), hide=["Weapon"])
    assert world(out, 1)["weapon"][0][2] < -300


def test_loop_ends_where_it_starts():
    from source2_tools.core.retarget import loop
    moved = dict(REST, upperarm=(REST["upperarm"][0], S.quat_mul(spin(0, 50), REST["upperarm"][1])))
    out = retarget(REST, [REST] * 5 + [moved] * 25, MAP, FIT, HERO, base())
    loop(out, 0.4)
    assert same(world(out, 29)["arm"][1], world(out, 0)["arm"][1])
    assert not same(world(out, 10)["arm"][1], world(out, 0)["arm"][1])


def test_turned_to_the_left():
    ahead = dict(REST, hips=((10, 0, 40), REST["hips"][1]))
    a, b = (retarget(REST, [REST, ahead], MAP, FIT, HERO, base(), yaw=y) for y in (0, 90))
    t = spin(2, 90)
    for name in ("pelvis", "arm", "finger"):
        assert same(world(b, 1)[name][1], S.quat_mul(t, world(a, 1)[name][1])), name
    assert world(a, 1)["pelvis"][0] == pytest.approx((5, 0, 60))
    assert world(b, 1)["pelvis"][0] == pytest.approx((0, 5, 60))
