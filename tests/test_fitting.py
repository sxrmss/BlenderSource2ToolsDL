"""Skeleton fitting math (plain pytest, no Maya)."""
import math

import pytest

from source2_tools.core import fitting
from source2_tools.core import scene as S

HERO = {  # name: (parent, world position) -- faces +X, left = +Y, Z up (inches)
    "root_motion": (None, (0, 0, 0)),
    "pelvis": ("root_motion", (-3, 0, 40)),
    "spine_2": ("pelvis", (-3, 0, 52)),
    "neck_0": ("spine_2", (-3, 0, 60)),
    "head": ("neck_0", (-3, 0, 66)),
    "leg_upper_L": ("pelvis", (-2, 3.5, 38)), "leg_upper_R": ("pelvis", (-2, -3.5, 38)),
    "leg_lower_L": ("leg_upper_L", (-2, 3.5, 20)), "leg_lower_R": ("leg_upper_R", (-2, -3.5, 20)),
    "ankle_L": ("leg_lower_L", (-3, 3.5, 3)), "ankle_R": ("leg_lower_R", (-3, -3.5, 3)),
    "ball_L": ("ankle_L", (2, 3.5, 0)), "ball_R": ("ankle_R", (2, -3.5, 0)),
    "arm_upper_L": ("spine_2", (-3, 8, 58)), "arm_upper_R": ("spine_2", (-3, -8, 58)),
}
MAP = {
    "Bip.Pelvis": "pelvis", "Bip.Spine2": "spine_2", "Bip.Neck": "neck_0", "Bip.Head": "head",
    "Bip.L_Thigh": "leg_upper_L", "Bip.R_Thigh": "leg_upper_R", "Bip.L_Calf": "leg_lower_L",
    "Bip.R_Calf": "leg_lower_R", "Bip.L_Foot": "ankle_L", "Bip.R_Foot": "ankle_R",
    "Bip.L_Toe0": "ball_L", "Bip.R_Toe0": "ball_R", "Bip.L_UpperArm": "arm_upper_L",
    "Bip.R_UpperArm": "arm_upper_R",
}


def skeleton(table, rename=None, rot_deg=0.0, scale=1.0, offset=(0.0, 0.0)):
    """World-space bones (identity rotations) from the table, rotated about Z, scaled, shifted."""
    names = list(table)
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    bones = []
    for n in names:
        par, (x, y, z) = table[n]
        px, py, pz = (0, 0, 0) if par is None else table[par][1]
        # local = world - parent world (all rotations identity)
        wx, wy = (x * c - y * s) * scale + offset[0], (x * s + y * c) * scale + offset[1]
        pwx, pwy = (px * c - py * s) * scale + offset[0], (px * s + py * c) * scale + offset[1]
        if par is None:
            local = (wx, wy, z * scale)
        else:
            local = (wx - pwx, wy - pwy, (z - pz) * scale)
        bones.append(S.Bone((rename or {}).get(n, n), -1 if par is None else names.index(par), local))
    return S.Skeleton(bones=bones)


def custom(rot_deg, scale, offset=(5.0, -7.0)):
    inv = {v: k for k, v in MAP.items()}
    return skeleton(HERO, rename=inv, rot_deg=rot_deg, scale=scale, offset=offset)


def scene_of(skel):
    # one vertex per bone so transform_scene has geometry to move
    pos = [w[0] for w in skel.world_transforms()]
    return S.Scene(skeleton=skel, meshes=[S.Mesh(name="m", positions=list(pos))])


def test_side_pairs():
    sk = skeleton(HERO)
    pairs = [(sk.bones[a].name, sk.bones[b].name) for a, b in fitting.side_pairs(sk)]
    assert ("leg_upper_L", "leg_upper_R") in pairs and ("ankle_L", "ankle_R") in pairs
    sk = custom(0, 1)
    names = [(sk.bones[a].name, sk.bones[b].name) for a, b in fitting.side_pairs(sk)]
    assert ("Bip.L_Thigh", "Bip.R_Thigh") in names


def test_facing_plus_x():
    ang, _how = fitting.facing_angle(skeleton(HERO))
    assert ang == pytest.approx(0.0, abs=1e-6)


def test_facing_minus_y_gives_plus_90():
    sk = custom(rot_deg=-90, scale=1)          # faces -Y like Source 1 models
    ang, _how = fitting.facing_angle(sk)
    assert ang == pytest.approx(-90.0, abs=1e-6)
    rot, _ = fitting.detect_rotation(sk, skeleton(HERO))
    assert rot == pytest.approx(90.0)


@pytest.mark.parametrize("facing", [0, 90, 180, -90, 37])
def test_any_facing(facing):
    rot, _ = fitting.detect_rotation(custom(rot_deg=facing, scale=1), skeleton(HERO))
    assert rot == pytest.approx(((-facing + 180) % 360) - 180, abs=1e-6)


def test_toe_fallback_when_no_side_names():
    tbl = {k: v for k, v in HERO.items()}
    sk = skeleton(tbl, rename={n: "bone%d" % i for i, n in enumerate(tbl)} | {"ball_L": "toe_x", "ball_R": "toe_y"},
                  rot_deg=-90)
    # toes only: 'toe_x' / 'toe_y' parents are ankles named bone*
    ang, how = fitting.facing_angle(sk)
    assert "foot" in how and ang == pytest.approx(-90.0, abs=1e-6)


def test_fit_scale_translate_and_ground():
    sc = scene_of(custom(rot_deg=-90, scale=0.5, offset=(5.0, -7.0)))
    fit = fitting.fit_custom_to_hero(sc, S.Scene(skeleton=skeleton(HERO)), MAP)
    assert fit.rotate_z == pytest.approx(90.0)
    assert fit.scale == pytest.approx(2.0, rel=1e-6)
    world = {b.name: w[0] for b, w in zip(sc.skeleton.bones, sc.skeleton.world_transforms())}
    hero = {n: v[1] for n, v in HERO.items()}
    assert world["Bip.Pelvis"][0] == pytest.approx(hero["pelvis"][0], abs=1e-6)
    assert world["Bip.Pelvis"][1] == pytest.approx(hero["pelvis"][1], abs=1e-6)
    for cn, hn in (("Bip.Head", "head"), ("Bip.L_Thigh", "leg_upper_L"), ("Bip.R_Foot", "ankle_R")):
        for k in range(3):
            assert world[cn][k] == pytest.approx(hero[hn][k], abs=1e-5)
    # feet (z=0 before) are still on the ground
    assert world["Bip.L_Toe0"][2] == pytest.approx(0.0, abs=1e-9)
    assert min(p[2] for p in sc.meshes[0].positions if True) >= -1e-9


def test_fit_no_apply_and_forced_rotation():
    sc = scene_of(custom(rot_deg=0, scale=1.5))
    before = list(sc.meshes[0].positions)
    fit = fitting.fit_custom_to_hero(sc, skeleton(HERO), MAP, rotate_z=0.0, apply=False)
    assert sc.meshes[0].positions == before
    assert fit.rotate_z == 0.0 and fit.scale == pytest.approx(1 / 1.5, rel=1e-6)


def test_fit_without_bone_map_uses_equal_names():
    sc = scene_of(skeleton(HERO, rot_deg=0, scale=2.0))
    fit = fitting.fit_custom_to_hero(sc, skeleton(HERO))
    assert fit.scale == pytest.approx(0.5, rel=1e-6)


def test_balloon_bones_are_not_toes():
    # a hero holding a balloon: "balloon_*" bones must not count as toes when detecting which way it faces
    t = dict(HERO)
    t["balloon_a_0"] = ("arm_upper_L", (-20, 10, 60))
    t["balloon_a_1"] = ("balloon_a_0", (-40, 10, 70))
    t["balloon_b_0"] = ("arm_upper_L", (-20, 12, 62))
    sk = skeleton(t)
    ang, why = fitting.facing_angle(sk)
    assert abs(ang) < 1e-6 and "pairs" in why


def _shoe_scene(skel, forward=(4.0, 0.0)):
    """Scene whose only vertices are shoes: a few points in front of each ankle, skinned to it."""
    world = [w[0] for w in skel.world_transforms()]
    pos, wts = [], []
    for i, b in enumerate(skel.bones):
        if "Foot" in b.name:
            a = world[i]
            for k in range(4):
                pos.append((a[0] + forward[0] + k * 0.1, a[1] + forward[1], 0.2 * k))
                wts.append([(i, 1.0)])
    return S.Scene(skeleton=skel, meshes=[S.Mesh(name="shoes", positions=pos, weights=wts)])


def test_mirrored_side_names_use_the_shoes():
    # faces +X like the hero, but its "L" bones are on its right side (names mirrored, e.g. some Blender exports)
    swapped = {k: (k.replace("L_", "#").replace("R_", "L_").replace("#", "R_")) for k in MAP}
    inv = {v: swapped[k] for k, v in MAP.items()}            # the bone on the hero's left is named "R_..."
    sk = skeleton(HERO, rename=inv)
    bm = dict(MAP)                                          # a map guessed from the names follows the wrong sides
    sc = _shoe_scene(sk)
    fit = fitting.fit_custom_to_hero(sc, skeleton(HERO), bm, apply=False)
    assert fit.mirrored
    assert abs(fit.rotate_z) < 1e-6                         # not spun around by the mirrored names
    fixed = fitting.swap_sides(bm)
    assert fixed["Bip.L_Thigh"] == "leg_upper_R" and fixed["Bip.Pelvis"] == "pelvis"


def test_correct_side_names_are_not_flagged():
    inv = {v: k for k, v in MAP.items()}
    sk = skeleton(HERO, rename=inv, rot_deg=-90.0)
    fit = fitting.fit_custom_to_hero(_shoe_scene(sk, forward=(0.0, -4.0)), skeleton(HERO), MAP, apply=False)
    assert not fit.mirrored
    assert abs(fit.rotate_z - 90.0) < 1e-6


def test_ground_ignores_props_outside_the_body():
    skel = S.Skeleton(bones=[S.Bone(name="root", parent=-1), S.Bone(name="hips", parent=0),
                             S.Bone(name="toe_x", parent=1), S.Bone(name="weapon", parent=0)])
    body = S.Mesh(name="body", positions=[(0, 0, 0.0), (0, 0, 60.0)], weights=[[(2, 1.0)], [(1, 1.0)]])
    gun = S.Mesh(name="gun", positions=[(0, 0, -7.5), (0, 0, 10.0)], weights=[[(3, 1.0)], [(3, 1.0)]])
    sc = S.Scene(skeleton=skel, meshes=[body, gun])
    assert fitting.model_ground(sc, {"hips": "pelvis"}) == 0.0          # unmapped toe still counts
    assert fitting.model_ground(sc) == -7.5
    assert fitting.model_ground(sc, {"root": "root_motion"}) == -7.5     # no pelvis: every vertex
