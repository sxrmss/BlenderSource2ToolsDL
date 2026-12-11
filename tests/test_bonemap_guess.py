"""Bone-map guessing for rigs with non-Source bone names (plain pytest, no Maya)."""
from source2_tools.core import bonemap_guess as G
from source2_tools.core import scene as S

HERO = ["root_motion", "pelvis", "spine_0", "spine_1", "spine_2", "spine_3", "neck_0", "head", "jaw_0",
        "clavicle_L", "clavicle_R", "arm_upper_L", "arm_upper_R", "arm_lower_L", "arm_lower_R", "hand_L", "hand_R",
        "leg_upper_L", "leg_upper_R", "leg_lower_L", "leg_lower_R", "ankle_L", "ankle_R", "ball_L", "ball_R",
        "ear_0_L", "ear_1_L", "ear_0_R", "ear_1_R", "tail_0", "tail_1",
        "finger_index_0_L", "finger_index_1_L", "finger_index_2_L", "finger_thumb_0_L"]


def skel(rows):
    """rows: (name, parent name or None, world position (x fwd, y left, z up)); identity rotations."""
    names = [r[0] for r in rows]
    pos = {r[0]: r[2] for r in rows}
    bones = []
    for n, par, p in rows:
        pp = pos[par] if par else (0, 0, 0)
        bones.append(S.Bone(n, names.index(par) if par else -1, tuple(a - b for a, b in zip(p, pp))))
    return S.Skeleton(bones)


def test_short_blender_names_fbx_escaped():
    # the "pink" style rig: armu/armd/legu/legd, a "spine" that is really the pelvis, one "torso" joint, FBX escapes
    s = skel([
        ("spine", None, (0, 0, 40)),
        ("torso", "spine", (0, 0, 52)),
        ("head", "torso", (0, 0, 70)),
        ("earFBXASC046l", "head", (0, 4, 80)), ("earFBXASC046r", "head", (0, -4, 80)),
        ("armuFBXASC046l", "torso", (0, 8, 62)), ("armdFBXASC046l", "armuFBXASC046l", (0, 18, 62)),
        ("handFBXASC046l", "armdFBXASC046l", (0, 26, 62)), ("hand2FBXASC046l", "handFBXASC046l", (0, 32, 62)),
        ("fingerFBXASC046l", "handFBXASC046l", (3, 28, 62)),
        ("armuFBXASC046r", "torso", (0, -8, 62)), ("armdFBXASC046r", "armuFBXASC046r", (0, -18, 62)),
        ("handFBXASC046r", "armdFBXASC046r", (0, -26, 62)),
        ("leguFBXASC046l", "spine", (0, 4, 40)), ("legdFBXASC046l", "leguFBXASC046l", (0, 4, 20)),
        ("footFBXASC046l", "legdFBXASC046l", (0, 4, 3)),
        ("leguFBXASC046r", "spine", (0, -4, 40)), ("legdFBXASC046r", "leguFBXASC046r", (0, -4, 20)),
        ("footFBXASC046r", "legdFBXASC046r", (0, -4, 3)),
    ])
    m = G.guess_bone_map(s, HERO)
    assert m["spine"] == "pelvis"                     # where the legs start, despite its name
    assert m["torso"] in ("spine_1", "spine_2")       # by height
    assert m["head"] == "head"
    assert m["armuFBXASC046l"] == "arm_upper_L" and m["armdFBXASC046r"] == "arm_lower_R"
    assert m["handFBXASC046l"] == "hand_L" and "hand2FBXASC046l" not in m   # hand end is not a second hand
    assert m["leguFBXASC046r"] == "leg_upper_R" and m["legdFBXASC046l"] == "leg_lower_L"
    assert m["footFBXASC046l"] == "ankle_L"
    assert m["earFBXASC046l"] == "ear_0_L" and m["earFBXASC046r"] == "ear_0_R"
    assert "fingerFBXASC046l" not in m                # unknown finger type: weights go to the hand
    assert G.count_core(m) >= 14


def test_numbered_spine_with_face_as_head():
    rig = skel([
        ("spine", None, (0, 0, 40)),
        ("thigh.L", "spine", (0, 4, 40)), ("thigh.R", "spine", (0, -4, 40)),
        ("spine.001", "spine", (0, 0, 45)), ("spine.002", "spine.001", (0, 0, 50)),
        ("spine.003", "spine.002", (0, 0, 55)), ("shoulder.L", "spine.003", (0, 4, 62)),
        ("spine.004", "spine.003", (0, 0, 62)), ("face", "spine.004", (0, 0, 66)),
        ("Eye.L", "face", (0, 2, 68)), ("Eye.R", "face", (0, -2, 68)),
    ])
    mapping = G.guess_bone_map(rig, HERO)
    assert mapping["face"] == "head" and mapping["spine.004"] == "neck_0"
    spine = [mapping["spine.%03d" % n] for n in (1, 2, 3)]
    assert spine == sorted(set(spine)) and all(b.startswith("spine_") for b in spine)


def test_mixamo_names():
    s = skel([
        ("mixamorig:Hips", None, (0, 0, 40)),
        ("mixamorig:Spine", "mixamorig:Hips", (0, 0, 45)),
        ("mixamorig:Spine1", "mixamorig:Spine", (0, 0, 50)),
        ("mixamorig:Spine2", "mixamorig:Spine1", (0, 0, 55)),
        ("mixamorig:Neck", "mixamorig:Spine2", (0, 0, 62)),
        ("mixamorig:Head", "mixamorig:Neck", (0, 0, 66)),
        ("mixamorig:LeftShoulder", "mixamorig:Spine2", (0, 3, 60)),
        ("mixamorig:LeftArm", "mixamorig:LeftShoulder", (0, 8, 60)),
        ("mixamorig:LeftForeArm", "mixamorig:LeftArm", (0, 18, 60)),
        ("mixamorig:LeftHand", "mixamorig:LeftForeArm", (0, 26, 60)),
        ("mixamorig:LeftHandIndex1", "mixamorig:LeftHand", (0, 29, 60)),
        ("mixamorig:LeftHandIndex2", "mixamorig:LeftHandIndex1", (0, 30, 60)),
        ("mixamorig:LeftHandThumb1", "mixamorig:LeftHand", (2, 27, 60)),
        ("mixamorig:RightUpLeg", "mixamorig:Hips", (0, -4, 38)),
        ("mixamorig:RightLeg", "mixamorig:RightUpLeg", (0, -4, 20)),
        ("mixamorig:RightFoot", "mixamorig:RightLeg", (0, -4, 3)),
        ("mixamorig:RightToeBase", "mixamorig:RightFoot", (4, -4, 0)),
        ("mixamorig:LeftUpLeg", "mixamorig:Hips", (0, 4, 38)),
    ])
    m = G.guess_bone_map(s, HERO)
    assert m["mixamorig:Hips"] == "pelvis"
    assert [m["mixamorig:Spine"], m["mixamorig:Spine1"], m["mixamorig:Spine2"]] == ["spine_0", "spine_1", "spine_3"] \
        or len({m["mixamorig:Spine"], m["mixamorig:Spine1"], m["mixamorig:Spine2"]}) == 3
    assert m["mixamorig:Neck"] == "neck_0" and m["mixamorig:Head"] == "head"
    assert m["mixamorig:LeftShoulder"] == "clavicle_L" and m["mixamorig:LeftArm"] == "arm_upper_L"
    assert m["mixamorig:LeftForeArm"] == "arm_lower_L" and m["mixamorig:LeftHand"] == "hand_L"
    assert m["mixamorig:LeftHandIndex1"] == "finger_index_0_L" and m["mixamorig:LeftHandIndex2"] == "finger_index_1_L"
    assert m["mixamorig:LeftHandThumb1"] == "finger_thumb_0_L"
    assert m["mixamorig:RightUpLeg"] == "leg_upper_R" and m["mixamorig:RightLeg"] == "leg_lower_R"
    assert m["mixamorig:RightFoot"] == "ankle_R" and m["mixamorig:RightToeBase"] == "ball_R"


def test_rigify_and_valvebiped_names():
    s = skel([
        ("DEF-pelvis", None, (0, 0, 40)),
        ("DEF-spine.001", "DEF-pelvis", (0, 0, 48)),
        ("DEF-spine.003", "DEF-spine.001", (0, 0, 58)),
        ("DEF-head", "DEF-spine.003", (0, 0, 66)),
        ("DEF-upper_arm.L", "DEF-spine.003", (0, 8, 60)),
        ("DEF-forearm.L", "DEF-upper_arm.L", (0, 18, 60)),
        ("DEF-hand.L", "DEF-forearm.L", (0, 26, 60)),
        ("DEF-thigh.L", "DEF-pelvis", (0, 4, 38)), ("DEF-shin.L", "DEF-thigh.L", (0, 4, 20)),
        ("DEF-thigh.R", "DEF-pelvis", (0, -4, 38)),
        ("tail.001", "DEF-pelvis", (-5, 0, 40)), ("tail.002", "tail.001", (-10, 0, 40)),
    ])
    m = G.guess_bone_map(s, HERO)
    assert m["DEF-pelvis"] == "pelvis" and m["DEF-head"] == "head"
    assert m["DEF-upper_arm.L"] == "arm_upper_L" and m["DEF-forearm.L"] == "arm_lower_L"
    assert m["DEF-thigh.L"] == "leg_upper_L" and m["DEF-shin.L"] == "leg_lower_L"
    assert m["tail.001"] == "tail_0" and m["tail.002"] == "tail_1"
    assert m["DEF-spine.001"] != m["DEF-spine.003"]

    v = skel([
        ("ValveBiped.Bip01_Pelvis", None, (0, 0, 40)),
        ("ValveBiped.Bip01_Spine4", "ValveBiped.Bip01_Pelvis", (0, 0, 58)),
        ("ValveBiped.Bip01_Head1", "ValveBiped.Bip01_Spine4", (0, 0, 66)),
        ("ValveBiped.Bip01_L_UpperArm", "ValveBiped.Bip01_Spine4", (0, 8, 60)),
        ("ValveBiped.Bip01_L_Forearm", "ValveBiped.Bip01_L_UpperArm", (0, 18, 60)),
        ("ValveBiped.Bip01_L_Thigh", "ValveBiped.Bip01_Pelvis", (0, 4, 38)),
        ("ValveBiped.Bip01_R_Thigh", "ValveBiped.Bip01_Pelvis", (0, -4, 38)),
    ])
    m = G.guess_bone_map(v, HERO)
    assert m["ValveBiped.Bip01_Pelvis"] == "pelvis" and m["ValveBiped.Bip01_L_Forearm"] == "arm_lower_L"
    assert m["ValveBiped.Bip01_Head1"] == "head"


def test_only_hero_bones_and_clean_name():
    s = skel([("pelvis", None, (0, 0, 40)), ("tail.001", "pelvis", (-5, 0, 40))])
    assert G.guess_bone_map(s, ["pelvis", "spine_0"]) == {"pelvis": "pelvis"}   # hero has no tail
    assert G.clean_name("ns:armuFBXASC046l") == "ns:armu.l"


def test_mmd_deform_leg_alone_or_alongside_motion_bone():
    rows = [("下半身", None, (0, 0, 40)), ("左足Ｄ", "下半身", (0, 4, 38))]
    assert G.guess_bone_map(skel(rows), HERO)["左足Ｄ"] == "leg_upper_L"
    rows.append(("左足", "下半身", (0, 4, 38)))
    assert G.guess_bone_map(skel(rows), HERO)["左足"] == "leg_upper_L"
    assert G.mmd_deform_source("右足先ＥＸ") == "右つま先"


def test_helper_bones_are_never_body_parts():
    s = skel([
        ("pelvis", None, (0, 0, 40)),
        ("weapon_target_hand_R", "pelvis", (0, 0, 0)),
        ("upperarm_twist_01_r", "pelvis", (0, -9, 60)),
        ("hand_r", "pelvis", (0, -26, 60)),
        ("hand_end_r", "hand_r", (0, -30, 60)),
    ])
    m = G.guess_bone_map(s, HERO)
    assert m.get("hand_r") == "hand_R"
    assert not any(k in m for k in ("weapon_target_hand_R", "upperarm_twist_01_r", "hand_end_r"))


def test_unused_copy_of_the_skeleton_is_dropped():
    """One armature per outfit: only the one the mesh follows may be mapped."""
    part = ["hips", "spine", "chest", "neck", "head", "l_arm", "l_hand", "r_arm", "r_hand", "l_leg", "l_foot"]
    rows = [("scene", None, (0, 0, 0))]
    for suffix in ("", "_0"):
        rows += [(p + suffix, "scene" if k == 0 else part[k - 1] + suffix, (0, 0, k)) for k, p in enumerate(part)]
    rows.append(("wing", "scene", (0, 0, 5)))
    sk = skel(rows)
    names = [b.name for b in sk.bones]
    sc = S.Scene(skeleton=sk)
    sc.meshes.append(S.Mesh("m", positions=[(0, 0, 0)], weights=[[(names.index("head_0"), 0.5),
                                                                  (names.index("l_foot_0"), 0.5)]]))
    assert G.drop_idle_copies(sc) == len(part)
    left = [b.name for b in sc.skeleton.bones]
    assert left == ["scene"] + [p + "_0" for p in part] + ["wing"]
    assert [left[b] for b, _w in sc.meshes[0].weights[0]] == ["head_0", "l_foot_0"]
    assert left[sc.skeleton.bones[left.index("spine_0")].parent] == "hips_0"
    assert G.drop_idle_copies(sc) == 0


def test_biped_fingers():
    rows = [("Bip01", None, (0, 0, 40)), ("Bip01 L Hand", "Bip01", (0, 20, 40)),
            ("Bip01 L Finger0", "Bip01 L Hand", (1, 21, 40)), ("Bip01 L Finger01", "Bip01 L Finger0", (1, 22, 40)),
            ("Bip01 L Finger1", "Bip01 L Hand", (0, 22, 40)), ("Bip01 L Finger1Nub", "Bip01 L Finger1", (0, 23, 40))]
    hero = HERO + ["finger_thumb_1_L", "finger_middle_0_L"]
    m = G.guess_bone_map(skel(rows), hero)
    assert m["Bip01 L Finger0"] == "finger_thumb_0_L" and m["Bip01 L Finger01"] == "finger_thumb_1_L"
    assert m["Bip01 L Finger1"] == "finger_middle_0_L" and "Bip01 L Finger1Nub" not in m     # a mitten
    rows.append(("Bip01 L Finger2", "Bip01 L Hand", (0, 22, 39)))
    assert G.guess_bone_map(skel(rows), hero)["Bip01 L Finger1"] == "finger_index_0_L"
