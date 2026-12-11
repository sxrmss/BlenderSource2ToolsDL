"""Cloth proxies: reading them back, what they drive, removing the ones a swap no longer needs."""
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
