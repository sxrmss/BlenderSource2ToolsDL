"""Compiled model import: .vmdl_c (loose or in a .vpk) to glTF through Source2Viewer-CLI."""
import os

import pytest

from source2_tools.core.formats import gltf, vpk
from source2_tools.core.pipeline import model_convert, paths

DEADLOCK = paths.find_deadlock()
S2V = paths.find_source2viewer()
NECRO = "models/heroes_wip/necro/necro.vmdl_c"

needs_tools = pytest.mark.skipif(not (DEADLOCK and S2V), reason="needs Deadlock + Source2Viewer")


def test_loose_root():
    root, rel = model_convert.loose_root("C:/mods/x/game/models/Heroes/a/b.vmdl_c")
    assert (root, rel) == ("C:/mods/x/game", "models/heroes/a/b.vmdl_c")
    root, rel = model_convert.loose_root("C:/models/stuff/models/b.vmdl_c")
    assert (root, rel) == ("C:/models/stuff", "models/b.vmdl_c")
    root, rel = model_convert.loose_root("C:/downloads/b.vmdl_c")
    assert (root, rel) == ("C:/downloads", "b.vmdl_c")


def test_list_vpk_models(tmp_path):
    p = str(tmp_path / "pak09_dir.vpk")
    vpk.write_vpk(p, {"models/b/two.vmdl_c": b"x", "models/a/one.vmdl_c": b"y", "materials/m.vmat_c": b"z"})
    assert model_convert.list_vpk_models(p) == ["models/a/one.vmdl_c", "models/b/two.vmdl_c"]


def test_vpk_with_several_models_needs_a_pick(tmp_path):
    p = str(tmp_path / "pak09_dir.vpk")
    vpk.write_vpk(p, {"models/a.vmdl_c": b"x", "models/b.vmdl_c": b"y"})
    with pytest.raises(model_convert.ToolError, match="2 models"):
        model_convert.to_glb(p, str(tmp_path / "out"), s2v=S2V or __file__)


def _check_glb(glb):
    g = gltf.Gltf.load(glb)
    assert g.js.get("meshes") and g.js.get("skins")
    pngs = [i["uri"] for i in g.js.get("images", [])]
    assert pngs and all(os.path.isfile(os.path.join(os.path.dirname(glb), u)) for u in pngs)


@needs_tools
def test_loose_vmdl_c_gets_materials_from_the_game(tmp_path):
    src = vpk.VpkReader(paths.deadlock_pak01(DEADLOCK)).extract(NECRO, str(tmp_path / "game"))
    _check_glb(model_convert.to_glb(src, str(tmp_path / "out"), deadlock_root=DEADLOCK, s2v=S2V))


@needs_tools
def test_vpk_model(tmp_path):
    data = vpk.VpkReader(paths.deadlock_pak01(DEADLOCK)).read(NECRO)
    p = str(tmp_path / "pak09_dir.vpk")
    vpk.write_vpk(p, {NECRO: data})
    _check_glb(model_convert.to_glb(p, str(tmp_path / "out"), deadlock_root=DEADLOCK, s2v=S2V))
