"""The physics preview's solver."""
import math

import pytest

from source2_tools.core import cloth_model as M
from source2_tools.core import cloth_sim as C
from source2_tools.core import scene as S

ID = (0.0, 0.0, 0.0, 1.0)
HANG = (0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4))        # +X points down


def chain(n=4, **params):
    base = dict({"goal_strength": 0.3, "goal_damping": 0.02, "gravity_z": 1.0, "twist_relax": 1.0, "bend_spring": 0.0}, **params)
    return [{"name": "b%d" % i, "parent": "b%d" % (i - 1) if i else None, "pos": (0.0, 0.0, 50.0 - 4.0 * i),
             "rot": HANG, "params": dict(base, simulate=i > 0)} for i in range(n)]


def pose(ch, dx=0.0, turn=ID):
    return [[(tuple(a + b for a, b in zip(S.quat_rotate(turn, j["pos"]), (dx, 0.0, 0.0))), S.quat_mul(turn, j["rot"])) for j in ch]]


def angle(a, b):
    return 2 * math.degrees(math.acos(min(1.0, abs(sum(x * y for x, y in zip(a, b))))))


WIDE = {"extrude_sides": 2, "extrude_radius": 7.5}


def test_goal_numbers_match_the_compiler():
    for g, d, vertex in ((0.5, 0.005, 0.15106), (0.65, 0.02, 0.336786), (0.7, 0.1, 0.567566), (0.08, 0.02, 0.796996)):
        f, v = M.goal_attraction(g, d)
        assert f == pytest.approx(g ** 3) and v == pytest.approx(vertex, abs=2e-5)


@pytest.mark.parametrize("extra", [{}, WIDE, dict(WIDE, extrude_sides=4)])
@pytest.mark.parametrize("gravity, sag", [(0.0, 1e-3), (1.0, 0.3)])
def test_a_hanging_chain_stays_put(extra, gravity, sag):
    ch = chain(gravity_z=gravity, **extra)
    sim = C.ClothSim([ch])
    sim.reset(pose(ch))
    for _ in range(128):
        sim.step(pose(ch))
    for (p, q), j in zip(sim.bones(pose(ch))[0], ch):
        assert math.dist(p, j["pos"]) < sag and angle(q, j["rot"]) < 1.0, j["name"]


@pytest.mark.parametrize("extra", [{}, WIDE])
def test_it_follows_a_turned_model(extra):
    ch = chain(gravity_z=0.0, **extra)
    turn = S.quat_normalize((0.1, 0.2, 0.3, 0.9))
    sim = C.ClothSim([ch])
    sim.reset(pose(ch, 5.0, turn))
    sim.step(pose(ch, 5.0, turn))
    for (p, q), (p0, q0) in zip(sim.bones(pose(ch, 5.0, turn))[0], pose(ch, 5.0, turn)[0]):
        assert math.dist(p, p0) < 0.01 and angle(q, q0) < 0.1


@pytest.mark.parametrize("extra", [{}, WIDE])
def test_it_trails_a_moving_model_then_comes_back(extra):
    ch = chain(**extra)
    sim = C.ClothSim([ch])
    sim.reset(pose(ch))
    for k in range(64):
        sim.step(pose(ch, 2.0 * k))
    trail = [p[0] - 126.0 for p, _q in sim.bones(pose(ch, 126.0))[0]]
    assert abs(trail[0]) < 1e-6 and trail[-1] < -1.0 and trail[-1] < trail[1]
    for _ in range(192):
        sim.step(pose(ch, 126.0))
    assert abs(sim.bones(pose(ch, 126.0))[0][-1][0][0] - 126.0) < 0.3


def test_the_root_points_at_the_next_bone():
    ch = chain()
    sim = C.ClothSim([ch])
    sim.reset(pose(ch))
    for k in range(20):
        sim.step(pose(ch, 3.0 * k))
    got = sim.bones(pose(ch, 57.0))[0]
    (p, q), (p2, _q) = got[:2]
    d = [b - a for a, b in zip(p, p2)]
    along = S.quat_rotate(q, (1.0, 0.0, 0.0))
    assert sum(x * y for x, y in zip(d, along)) / math.dist(p, p2) > 0.99


def test_full_goal_strength_is_rigid():
    ch = chain(goal_strength=1.0)
    sim = C.ClothSim([ch])
    sim.reset(pose(ch))
    for k in range(10):
        sim.step(pose(ch, 5.0 * k))
    assert all(math.dist(a[0], b[0]) < 1e-6 for a, b in zip(sim.bones(pose(ch, 45.0))[0], pose(ch, 45.0)[0]))


def test_stray_radius_limits_the_swing():
    ch = chain(goal_strength=0.0, stray_radius=1.0)
    sim = C.ClothSim([ch])
    sim.reset(pose(ch))
    for k in range(30):
        sim.step(pose(ch, 4.0 * k))
        assert all(math.dist(a[0], b[0]) < 1.01 for a, b in zip(sim.bones(pose(ch, 4.0 * k))[0], pose(ch, 4.0 * k)[0]))


def test_capsules_push_out():
    assert C._push_out((1.0, 0.0, 5.0), 0.5, ((0, 0, 0), (0, 0, 10), 2.0, 2.0)) == pytest.approx((2.5, 0.0, 5.0))
    assert C._push_out((4.0, 0.0, 5.0), 0.5, ((0, 0, 0), (0, 0, 10), 2.0, 2.0)) == (4.0, 0.0, 5.0)


@pytest.mark.parametrize("kind", ["hair", "tail", "breast"])
def test_chains_are_no_ribbons_unless_asked(kind):
    from source2_tools.core import physics as P
    joints = [P.Joint("a", -1, False, (0, 0, 9), name="a"), P.Joint("b", 0, True, (0, 0, 4), name="b")]
    table = M.attrs_defaults({"extrude_sides": {"default": 2}, "extrude_radius": {"default": 7.5}})
    for wide in (False, True):
        params = P.joint_params(P.Chain("a", kind, "head", joints), wide=wide)
        ch = [{"name": d["joint_name"], "parent": d.get("joint_parent"), "pos": j.pos, "params": d}
              for j, d in zip(joints, params)]
        got = M.compile_cloth([ch], None, [table])
        assert any(n["name"].startswith("$") for n in got["nodes"]) == (wide and kind == "tail")


def test_the_sliders():
    from source2_tools.core import physics as P
    base = P.preset("hair")
    assert P.preset("hair", feel={"softness": 1.0, "bounce": 1.0, "swing": 1.0}) == base
    soft = P.preset("hair", feel={"softness": 2.0})
    assert (soft["goal"] / base["goal"]) ** 1.5 == pytest.approx(0.5)            # half as fast a spring
    assert P.preset("hair", feel={"bounce": 2.0})["damping"] == pytest.approx(base["damping"] / 2)
    assert P.preset("hair", feel={"swing": 0.5})["stray"] == pytest.approx(base["stray"] / 2)
    assert P.preset("hair", feel={"softness": 0.25})["goal"] == 1.0


def test_short_ends_are_lengthened():
    from source2_tools.core import physics as P

    def strand(kind, end):
        return P.Chain("a", kind, "head", [P.Joint("a", -1, False, (0, 0, 50)), P.Joint("b", 0, True, (0, 0, 40)),
                                           P.Joint("", 1, True, end, end=True)])
    hair, long_, jiggle = strand("hair", (0, 0, 39.5)), strand("hair", (0, 0, 33)), strand("breast", (0.5, 0, 40))
    moved = P.lengthen_tips([hair, long_, jiggle], {"b": (6.0, 0.0, 37.0)}, 70.0)
    assert moved == ["b", "b"]
    assert hair.joints[2].pos == pytest.approx((0, 0, 34)) and long_.joints[2].pos == (0, 0, 33)
    assert jiggle.joints[2].pos == (6.0, 0.0, 37.0)


def test_joints_hit_only_the_layers_they_are_clear_of():
    from source2_tools.core import physics as P
    ch = P.Chain("a", "hair", "head", [P.Joint("a", -1, False, (0, 0, 9), name="a"), P.Joint("b", 0, True, (0, 0, 4), name="b")])
    off = P.joint_params(ch)[1]
    on = P.joint_params(ch, hits={"b": (False, True, False, True)})[1]
    assert off["collision_radius"] == 0.0 and not off["collision_layer_1"]
    assert on["collision_radius"] == P.HIT_RADIUS
    assert [on["collision_layer_%d" % k] for k in range(4)] == [False, True, False, True]


def test_the_preview_respects_layers():
    for bits, moved in ((1, True), (2, False)):
        ch = chain(gravity_z=0.0, collision_radius=0.4, collision_layer_0=True, collision_layer_1=False)
        sim = C.ClothSim([ch])
        sim.reset(pose(ch))
        for _ in range(20):
            sim.step(pose(ch), [((1.0, 0.0, 42.0), (1.0, 0.0, 42.0), 3.0, 3.0, bits)])
        assert (abs(sim.bones(pose(ch))[0][2][0][0]) > 0.5) == moved


def test_clearance():
    assert C.clearance((5.0, 0.0, 5.0), ((0, 0, 0), (0, 0, 10), 2.0, 2.0, 1)) == pytest.approx(3.0)
