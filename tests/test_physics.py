"""Physics-bone detection, naming and vmdl nodes (plain pytest, no Blender)."""
from source2_tools.core import bonemap_guess as G
from source2_tools.core import physics as P
from source2_tools.core import scene as S
from source2_tools.core.formats import kv3
from source2_tools.core.pipeline import vmdl


def skel(rows):
    names = [r[0] for r in rows]
    pos = {r[0]: r[2] for r in rows}
    bones = []
    for n, par, p in rows:
        pp = pos[par] if par else (0, 0, 0)
        bones.append(S.Bone(n, names.index(par) if par else -1, tuple(a - b for a, b in zip(p, pp))))
    return S.Skeleton(bones)


RIG = skel([
    ("pelvis", None, (0, 0, 40)), ("spine", "pelvis", (0, 0, 50)), ("head", "spine", (0, 0, 70)),
    ("arm.L", "spine", (0, 8, 62)),
    ("hair_1", "head", (-2, 0, 72)), ("hair_2", "hair_1", (-3, 0, 66)), ("hair_3", "hair_2", (-3, 0, 60)),
    ("breast.L", "spine", (3, 2, 58)),
    ("skirt_root", "pelvis", (0, 0, 40)),
    ("skirt_a1", "skirt_root", (3, 0, 39)), ("skirt_a2", "skirt_a1", (4, 0, 34)),
    ("skirt_b1", "skirt_root", (0, 3, 39)), ("skirt_b2", "skirt_b1", (0, 4, 34)),
    ("skirt_c1", "skirt_root", (-3, 0, 39)), ("skirt_c2", "skirt_c1", (-4, 0, 34)),
    ("sleeve_follow.L", "arm.L", (0, 8, 62)),
    ("hair_ik", "head", (0, 0, 80)),
])
MAPPED = {"pelvis", "spine", "head", "arm.L"}


def test_classify():
    assert P.classify("hair_front_L") == "hair"
    assert P.classify("スカート3_2.L") == "skirt"
    assert P.classify("胸.R") == "breast"
    assert P.classify("elbow") is None            # "bow" only matches a whole word
    assert P.classify("hair_ik") is None


def test_detect_chains():
    chains, rigid = P.detect_chains(RIG, MAPPED)
    by = {c.name: c for c in chains}
    assert set(by) == {"hair_1", "breast.L", "skirt_a1", "skirt_b1", "skirt_c1"}
    hair = by["hair_1"]
    assert [j.source for j in hair.joints] == ["hair_1", "hair_2", "hair_3", ""]
    assert [j.simulate for j in hair.joints] == [False, True, True, True]
    assert hair.joints[-1].end and hair.anchor == "head"
    assert by["skirt_a1"].anchor == "skirt_root"
    assert "skirt_root" in rigid                  # a hub stays rigid
    assert "sleeve_follow.L" in rigid             # a lone bone on its parent's joint just follows it


def test_unweighted_bones_are_dropped():
    weights = {"hair_1": 5.0, "hair_2": 5.0, "skirt_a1": 1.0}
    chains, _rigid = P.detect_chains(RIG, MAPPED, weights)
    by = {c.name: c for c in chains}
    assert set(by) == {"hair_1", "skirt_a1"}
    assert [j.source for j in by["hair_1"].joints] == ["hair_1", "hair_2", ""]   # hair_3 becomes the end point


def test_ascii_name():
    used = set()
    assert P.ascii_name("ツインテ1.R", used) == "twintail_1_R"
    assert P.ascii_name("前髪", used) == "front_hair"
    assert P.ascii_name("前髪", used) == "front_hair_2"
    assert P.ascii_name("スカート10_3.L", used) == "skirt_10_3_L"
    assert P.ascii_name("謎", used, fallback="cloth") == "cloth"


def test_mesh_hints_follow_numbered_garment_chains_only():
    rig = skel([("hips", None, (0, 0, 50)), ("X_0_8", "hips", (2, 0, 40)),
                ("X_1_8", "X_0_8", (2, 0, 30)), ("other_1", "hips", (0, 1, 41)),
                ("leg_1", "hips", (0, 0, 40)), ("leg_2", "leg_1", (0, 0, 30))])
    hints = {"X_1_8": "skirt", "other_1": "skirt", "leg_1": "skirt"}
    chains, _ = P.detect_chains(rig, {"hips", "leg_2"}, mesh_kinds=hints)
    assert [(c.name, c.kind) for c in chains] == [("X_0_8", "skirt")]


def test_weighted_strand_can_branch():
    rig = skel([("head", None, (0, 0, 60)), ("后发_1", "head", (0, 0, 58)),
                ("后发_2", "后发_1", (0, 0, 54)), ("side_hair", "后发_1", (1, 0, 55)),
                ("fringe", "后发_1", (-1, 0, 55))])
    chains, rigid = P.detect_chains(rig, {"head"})
    assert [c.name for c in chains] == ["后发_1"]
    assert not rigid


def test_joint_params():
    chain = next(ch for ch in P.detect_chains(RIG, MAPPED)[0] if ch.kind == "hair")
    for j in chain.joints:
        j.name = P.ascii_name(j.source or "tip")
    params = P.joint_params(chain)
    assert params[0]["simulate"] is False and "joint_parent" not in params[0]
    assert params[0]["allow_rotation"] is True
    assert all(j["simulate"] for j in params[1:])
    assert params[1]["joint_parent"] == params[0]["joint_name"]
    assert params[1]["goal_strength"] >= params[-1]["goal_strength"]
    assert params[1]["collision_layer_0"] is False


def test_mmd_bone_map():
    rig = skel([
        ("全ての親", None, (0, 0, 0)), ("センター", "全ての親", (0, 0, 30)),
        ("下半身", "センター", (0, 0, 40)), ("上半身", "センター", (0, 0, 40)), ("上半身2", "上半身", (0, 0, 50)),
        ("首", "上半身2", (0, 0, 60)), ("頭", "首", (0, 0, 64)),
        ("肩.L", "上半身2", (0, 3, 58)), ("腕.L", "肩.L", (0, 8, 58)), ("ひじ.L", "腕.L", (0, 18, 58)),
        ("手首.L", "ひじ.L", (0, 26, 58)),
        ("足.L", "下半身", (0, 4, 38)), ("ひざ.L", "足.L", (0, 4, 20)), ("足首.L", "ひざ.L", (0, 4, 3)),
        ("足.R", "下半身", (0, -4, 38)), ("ひざ.R", "足.R", (0, -4, 20)), ("足首.R", "ひざ.R", (0, -4, 3)),
        ("足ＩＫ.L", "全ての親", (0, 4, 3)),
    ])
    hero = ["pelvis", "spine_0", "spine_1", "spine_2", "spine_3", "neck_0", "head", "clavicle_L", "arm_upper_L",
            "arm_lower_L", "hand_L", "leg_upper_L", "leg_upper_R", "leg_lower_L", "leg_lower_R", "ankle_L", "ankle_R"]
    m = G.guess_bone_map(rig, hero)
    assert m["下半身"] == "pelvis" and m["頭"] == "head" and m["首"] == "neck_0"
    assert m["腕.L"] == "arm_upper_L" and m["ひじ.L"] == "arm_lower_L" and m["手首.L"] == "hand_L"
    assert m["足.R"] == "leg_upper_R" and m["ひざ.L"] == "leg_lower_L" and m["足首.L"] == "ankle_L"
    assert m["上半身"].startswith("spine_") and m["上半身2"].startswith("spine_")
    assert "足ＩＫ.L" not in m


def test_vmdl_physics_nodes():
    doc = kv3.Document({"rootNode": {"_class": "RootNode", "children": []}})
    vmdl.add_cloth_chain(doc, "hair_1", [{"joint_name": "hair_1", "simulate": False},
                                         {"joint_name": "hair_2", "joint_parent": "hair_1", "simulate": True}])
    vmdl.add_cloth_chain(doc, "hair_1", [{"joint_name": "hair_1", "simulate": False}])     # replaces
    vmdl.add_jiggle_bone(doc, "breast_L", P.jiggle_params(3.0))
    vmdl.add_cloth_capsule(doc, "leg_capsule", "leg_upper_L", (0, 0, 0), (20, 0, 0), 4.0)
    assert vmdl.list_physics(doc) == {"chains": ["hair_1"], "jiggle": ["breast_L"], "capsules": ["leg_capsule"]}
    back = kv3.loads(kv3.dumps(doc))
    assert vmdl.list_cloth_chains(back) == ["hair_1"]
    assert vmdl.softbody(back, create=False)["children"][0]["_class"] == "ClothParams"


def test_keep_proportions():
    from source2_tools.core import proportions

    def chain(neck):
        return skel([("root", None, (0, 0, 0)), ("pelvis", "root", (0, 0, 40)), ("spine", "pelvis", (0, 0, 50)),
                     ("head", "spine", (0, 0, 50 + neck)), ("hair", "head", (0, 0, 55 + neck))])

    hero, fit = chain(20), chain(10)                 # the hero's neck is twice as long as the model's
    scene = S.Scene(skeleton=fit)
    scene.meshes.append(S.Mesh("m", positions=[(0, 0, 45), (0, 0, 62), (0, 0, 66)],
                               faces=[(0, 1, 2)], weights=[[(1, 1.0)], [(3, 1.0)], [(4, 1.0)]]))
    hero.bones.pop()                                 # "hair" is a physics bone, not a hero bone
    twins = proportions.keep_proportions(scene, hero, extra=["hair"], ground=False)
    assert [t.source for t in twins] == ["pelvis", "spine", "head"]
    sk = scene.skeleton
    names = [b.name for b in sk.bones]
    world = dict(zip(names, (w[0] for w in sk.world_transforms())))
    assert world["head"][2] == 70 and world["head_fit"][2] == 60       # hero bone untouched, twin at model length
    assert names[sk.bones[names.index("hair")].parent] == "head_fit"
    assert names[sk.bones[names.index("pelvis_fit")].parent] == "pelvis"
    assert scene.meshes[0].positions == [(0, 0, 45), (0, 0, 62), (0, 0, 66)]   # same orientations: shape kept
    assert [names[vw[0][0]] for vw in scene.meshes[0].weights] == ["pelvis_fit", "head_fit", "hair"]


def test_native_cloth_keeps_runtime_weights():
    from source2_tools.core import proportions
    sk = skel([("pelvis", None, (0, 0, 0)), ("head", "pelvis", (0, 0, 12)), ("braid", "head", (0, 1, 10))])
    scene = S.Scene(skeleton=sk)
    scene.meshes.append(S.Mesh("strand", positions=[(0, 1, 9)], weights=[[(2, 1.0)]]))
    twins = proportions.keep_proportions(scene, sk, native_cloth={"braid"})
    assert "braid" not in {t.source for t in twins}
    weighted_index = scene.meshes[0].weights[0][0][0]
    assert scene.skeleton.bones[weighted_index].name == "braid"


def test_fixed_cloth_anchors_can_keep_body_proportions():
    doc = kv3.Document({"rootNode": {"_class": "RootNode", "children": []}})
    vmdl.add_cloth_chain(doc, "thigh", [{"joint_name": "thigh", "simulate": False, "allow_rotation": False}])
    vmdl.add_cloth_chain(doc, "earring", [{"joint_name": "earring", "simulate": False, "allow_rotation": True},
                                         {"joint_name": "tip", "joint_parent": "earring", "simulate": True}])
    assert vmdl.cloth_joint_names(doc) == {"earring", "tip"}
