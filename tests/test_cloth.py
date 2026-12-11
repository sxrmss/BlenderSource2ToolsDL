"""Cloth proxies: reading them back, what they drive, removing the ones a swap no longer needs."""
import math

from source2_tools.core import cloth_proxy as CP
from source2_tools.core import physics as P
from source2_tools.core import scene as S
from source2_tools.core.formats import dmx_model, kv3
from source2_tools.core.pipeline import vmdl


def _save(path, floats=None, weights=((0, 1), (1, 1), (1, 1))):
    sk = S.Skeleton([S.Bone("pelvis", -1, (0, 0, 40)), S.Bone("coat", 0, (0, 0, -5))])
    m = S.Mesh("m", positions=[(0, 0, 0), (1, 0, 0), (1, 1, 0)], faces=[(0, 1, 2)], normals=[(0, 0, 1)] * 3,
               weights=[[(b, float(w))] for b, w in weights], face_materials=[0])
    m.vertex_floats = dict(floats or {})
    dmx_model.save_scene(S.Scene(skeleton=sk, meshes=[m], materials=[S.Material("cloth", "cloth")]), str(path))


ENABLE = {"cloth_enable": [0.0, 1.0, 1.0], "cloth_goal_strength_v2": [0.75, 0.5, 0.25]}


def _doc(**proxy):
    node = {"_class": "ClothProxyMeshFile", "name": "proxy", "filename": "proxy.dmx", "back_solve_joints": True}
    node.update(proxy)
    return kv3.Document({"rootNode": {"_class": "RootNode", "children": [
        {"_class": "RenderMeshList", "children": [{"_class": "RenderMeshFile", "name": "a", "filename": "a.dmx"}]},
        {"_class": "ClothProxyMeshList", "children": [node]},
        {"_class": "Softbody", "children": [
            {"_class": "ClothSpring", "name": "s", "cloth_node_0": "$cloth_m0p1", "cloth_node_1": "coat"},
            {"_class": "ClothNode", "name": "n", "cloth_node_root_bone": "tag", "is_static_node": False}]}]}})


def test_painted_maps_round_trip(tmp_path):
    _save(tmp_path / "p.dmx", ENABLE)
    got = dmx_model.load_scene(str(tmp_path / "p.dmx")).meshes[0].vertex_floats
    assert got == ENABLE


def test_joints_driven_by_proxies_and_nodes(tmp_path):
    _save(tmp_path / "proxy.dmx", ENABLE)
    assert vmdl.cloth_joint_names(_doc(), str(tmp_path)) == {"coat", "tag"}      # the fixed vertex's bone isn't driven
    assert vmdl.cloth_joint_names(_doc(back_solve_joints=False), str(tmp_path)) == {"tag"}
    assert vmdl.cloth_joint_names(_doc()) == {"tag"}
    assert vmdl.cloth_joint_names(_doc(), str(tmp_path), ["proxy"]) == {"tag"}


def test_unused_hero_proxy_is_removed(tmp_path):
    _save(tmp_path / "proxy.dmx", ENABLE)
    _save(tmp_path / "a.dmx", weights=[(0, 1)] * 3)
    doc = _doc()
    assert vmdl.remove_stale_proxies(doc, str(tmp_path)) == ["proxy"]
    assert not vmdl.list_cloth_proxies(doc)
    assert [n["_class"] for n in vmdl.softbody(doc)["children"]] == ["ClothNode"]


def test_hero_proxy_stays_while_something_follows_it(tmp_path):
    _save(tmp_path / "proxy.dmx", ENABLE)
    _save(tmp_path / "a.dmx")
    assert vmdl.remove_stale_proxies(_doc(), str(tmp_path)) == []
    _save(tmp_path / "a.dmx", ENABLE, [(0, 1)] * 3)                       # a kept hero mesh painted for the proxy
    doc = _doc(back_solve_joints=False, add_bones_to_render_mesh=True)
    assert vmdl.remove_stale_proxies(doc, str(tmp_path)) == []
    assert len(vmdl.softbody(doc)["children"]) == 2


# --------------------------------------------------------------------------- chains and sheets
def skirt(n=8, links=3, radius=8.0, arc=2 * math.pi, kind="skirt", prefix="skirt", sk=None):
    sk = sk or S.Skeleton([S.Bone("pelvis", -1, (0, 0, 40))])
    world = [w[0] for w in sk.world_transforms()]
    chains = []
    for c in range(n):
        a = arc * c / n
        joints = []
        for r in range(links + 1):
            rad = radius + r
            p = (rad * math.cos(a), rad * math.sin(a), 40 - 5.0 * r)
            name = "%s_%d_%d" % (prefix, c, r)
            parent = 0 if r == 0 else len(sk.bones) - 1
            sk.bones.append(S.Bone(name, parent, tuple(x - y for x, y in zip(p, world[parent]))))
            world.append(p)
            joints.append(P.Joint(name, r - 1, r > 0, p, end=r == links, name=name))
        chains.append(P.Chain(joints[0].name, kind, "pelvis", joints))
    return sk, chains


def test_wide_chains():
    _sk, chains = skirt(n=1, kind="tail")
    wide = P.joint_params(chains[0], wide=True)
    assert all(j["extrude_sides"] == 4 and j["twist_relax"] == 0.0 for j in wide)
    assert P.joint_params(chains[0])[0]["extrude_sides"] == 0
    _sk, chains = skirt(n=1, kind="hair")
    assert P.joint_params(chains[0], wide=True)[0]["extrude_sides"] == 0


def _edges(mesh):
    out = {}
    for f in mesh.faces:
        for k in range(len(f)):
            e = frozenset((f[k], f[k - 1]))
            out[e] = out.get(e, 0) + 1
    return out


def test_skirt_becomes_one_closed_sheet():
    sk, chains = skirt()
    (mesh, names), = CP.build(chains, sk)
    assert names == [c.name for c in chains]
    assert len(mesh.faces) == 8 * 2 * 3 and not mesh.validate()
    assert max(_edges(mesh).values()) == 2                    # manifold
    assert sum(v == 1 for v in _edges(mesh).values()) == 2 * 16      # open only at the waist and the hem
    maps = mesh.vertex_floats
    assert set(maps["cloth_enable"]) == {1.0}
    tops = [i for i, g in enumerate(maps["cloth_goal_strength_v2"]) if g == 1.0]
    assert len(tops) == 16
    firsts = {i for i, b in enumerate(sk.bones) if b.name.endswith("_0")}
    assert all({b for b, _w in mesh.weights[i]} <= firsts for i in tops)
    assert all(abs(sum(w for _b, w in vw) - 1.0) < 1e-9 for vw in mesh.weights)
    ends = {i for i, b in enumerate(sk.bones) if b.name.endswith("_3")}
    assert not any(b in ends for vw in mesh.weights for b, _w in vw)


def test_half_skirt_stays_open():
    sk, chains = skirt(n=5, arc=math.radians(150))
    (mesh, _names), = CP.build(chains, sk)
    assert len(mesh.faces) == 4 * 2 * 3


def test_layers_are_separate_sheets():
    sk, inner = skirt(radius=6.0)
    sk, outer = skirt(radius=12.0, prefix="outer", sk=sk)
    got = CP.build(inner + outer, sk)
    assert sorted(len(n) for _m, n in got) == [8, 8]


def test_uneven_chains_and_lone_chains():
    sk, long = skirt(n=2, links=4, arc=0.6)
    (mesh, _n), = CP.build(long, sk)
    long[1].joints = long[1].joints[:3]
    (mesh, _n), = CP.build(long, sk)
    assert not mesh.validate() and all(len(set(f)) == len(f) >= 3 for f in mesh.faces)
    assert CP.build(long[:1], sk) == []
    sk, hair = skirt(kind="hair")
    assert CP.build(hair, sk) == []


def test_add_cloth_proxy():
    doc = _doc()
    vmdl.add_cloth_proxy(doc, "mine", "models\\a\\p.dmx")
    vmdl.add_cloth_proxy(doc, "mine", "models\\a\\p.dmx")
    assert [(n["name"], n["filename"]) for n in vmdl.list_cloth_proxies(doc)] == [
        ("proxy", "proxy.dmx"), ("mine", "models/a/p.dmx")]


def test_every_bone_sits_on_its_own_row():
    """The solver puts a bone on the cloth vertex that follows it most."""
    sk, chains = skirt()
    (mesh, _names), = CP.build(chains, sk)
    world = [w[0] for w in sk.world_transforms()]
    for ch in chains:
        for j in ch.joints[:-2]:
            b = sk.index(j.name)
            near = max(range(len(mesh.positions)), key=lambda i: dict(mesh.weights[i]).get(b, 0.0))
            assert math.dist(mesh.positions[near], world[b]) < 1e-6, j.name


def test_sheet_and_chain_share_their_settings():
    _sk, chains = skirt()
    joint = P.joint_params(chains[0], collide=True)[1]
    first = CP.cloth_maps("skirt", collide=True)(0.0, 5.0)
    assert first["cloth_goal_strength_v2"] == joint["goal_strength"]
    assert first["cloth_goal_damping"] == joint["goal_damping"]
    assert first["cloth_collision_radius"] == joint["collision_radius"]


def test_cloth_never_drives_the_body():
    """Any bone a simulated vertex follows is taken over by the solver: never one of the body's."""
    sk, chains = skirt()
    (mesh, _names), = CP.build(chains, sk)
    assert all(sk.bones[b].name != "pelvis" for e, vw in zip(mesh.vertex_floats["cloth_enable"], mesh.weights)
               for b, _w in vw if e > 0.0)
    own = S.Mesh("own", weights=[[(0, 1.0)], [(0, 0.6), (1, 0.4)], [(0, 1.0)]],
                 vertex_floats={k: [v] * 3 for k, v in CP.HELD.items()})
    own.vertex_floats["cloth_enable"] = [0.0, 1.0, 1.0]
    CP.free_body(own, {1})
    assert own.weights[:2] == [[(0, 1.0)], [(1, 1.0)]]
    assert own.vertex_floats["cloth_enable"] == [0.0, 1.0, 0.0]


def test_cloth_moving_the_body_is_caught():
    from source2_tools.core.pipeline import compiled
    text = """m_CtrlName =
        [
            "leg_upper_L",
            "skirt_1",
            "$cloth_m0p0",
            "pelvis_fit",
        ]
        m_nStaticNodes = 1
        m_nRotLockStaticNodes = 1"""
    driven = compiled.parse_cloth_driven(text)
    assert driven == {"skirt_1", "pelvis_fit"}                # the fixed leg only collides
    assert compiled.stolen_bones(driven, ["Skirt_1"]) == ["pelvis_fit"]
    assert compiled.parse_cloth_driven("no cloth here") == set()
    turned = text.replace("m_nStaticNodes = 1", "m_nStaticNodes = 2").replace('"skirt_1"', '"spine_1"', 1)
    assert "spine_1" in compiled.parse_cloth_driven(turned)  # fixed, but its rotation is the cloth's


def test_parts_below_the_cloth_are_found():
    from source2_tools.core.pipeline import compiled
    sk = S.Skeleton([S.Bone("root", -1), S.Bone("Cape", 0), S.Bone("pin", 1), S.Bone("gem_fit", 2), S.Bone("arm_fit", 0)])
    assert compiled.frozen_bones({"cape"}, sk, ["gem_fit", "arm_fit"]) == ["gem_fit"]
    assert compiled.frozen_bones(set(), sk, ["gem_fit", "arm_fit"]) == []


def test_body_taken_by_our_own_sheet_is_found(tmp_path):
    from source2_tools.core.pipeline import compiled
    _save(tmp_path / "proxy.dmx", ENABLE, [(1, 1), (0, 1), (1, 1)])               # simulated, but follows the pelvis
    allowed = {"coat"} | vmdl.cloth_joint_names(_doc(), str(tmp_path), ["proxy"])
    assert compiled.stolen_bones({"coat", "pelvis", "tag"}, allowed) == ["pelvis"]


def test_wind_starts_by_itself():
    doc = _doc()
    vmdl.add_wind(doc, 8.0)
    vmdl.add_wind(doc, 5.0)
    winds = [n for n in kv3.walk(doc) if n.get("_class") == "ClothEffectWind"]
    auto = [n for n in kv3.walk(doc) if n.get("game_class") == "cloth_auto_effect"]
    assert [w["wind_speed_mph"] for w in winds] == [5.0] and len(auto) == 1
    assert auto[0]["game_keys"]["name"] == winds[0]["name"]




def test_wind_needs_width():
    _sk, chains = skirt(n=1, kind="hair")
    assert P.joint_params(chains[0], wind=True)[0]["extrude_sides"] == 4
    _sk, chains = skirt(n=1, kind="breast")
    assert P.joint_params(chains[0], wind=True)[0]["extrude_sides"] == 0


def test_parts_shown_with_a_body_group():
    doc = _doc()
    doc.root["rootNode"]["children"] += [
        {"_class": "BodyGroupList", "children": [
            {"_class": "BodyGroup", "name": "gun", "children": [
                {"_class": "BodyGroupChoice", "name": "on", "meshes": ["a"]},
                {"_class": "BodyGroupChoice", "name": "off", "meshes": []}]},
            {"_class": "BodyGroup", "name": "only", "children": [{"_class": "BodyGroupChoice", "name": "x"}]}]},
        {"_class": "LODGroupList", "children": [{"_class": "LODGroup", "mesh_references": [{"mesh_name": "a"}]}]}]
    assert vmdl.body_groups(doc) == [("gun", ["on", "off"])]
    vmdl.add_part(doc, "hat", "x/hat.dmx", "gun", ["off"])
    assert ("hat", "x/hat.dmx") in vmdl.list_render_meshes(doc)
    choice = {n["name"]: n.get("meshes") for n in kv3.walk(doc) if n.get("_class") == "BodyGroupChoice"}
    assert choice == {"on": ["a"], "off": ["hat"], "x": None}
    assert {"mesh_name": "hat"} in next(n for n in kv3.walk(doc) if n.get("_class") == "LODGroup")["mesh_references"]
