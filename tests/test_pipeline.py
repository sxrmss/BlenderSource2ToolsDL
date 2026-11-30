"""Tests for formats/kv3, formats/vpk and the pipeline package (paths, heroes, vmdl, compile, package).

Run fast tests:   python -m pytest tests/test_pipeline.py -m "not slow"
Run everything:   python -m pytest tests/test_pipeline.py
The slow tests drive the real CS2 resourcecompiler + Source2Viewer-CLI (needs Deadlock + CS2 + tools).
"""
import copy
import os
import shutil

import pytest

from source2_tools.core.formats import kv3, vpk
from source2_tools.core.pipeline import compile as compile_mod
from source2_tools.core.pipeline import decompile, heroes, package, paths, vmdl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets", "graves_original")
NECRO_REL = "models/heroes_wip/necro/necro.vmdl"
NECRO_VMDL = os.path.join(ASSETS, *NECRO_REL.split("/"))

DEADLOCK = paths.find_deadlock()
CS2 = paths.find_cs2()
S2V = paths.find_source2viewer()

needs_necro = pytest.mark.skipif(not os.path.isfile(NECRO_VMDL), reason="decompiled necro asset missing")
needs_deadlock = pytest.mark.skipif(not DEADLOCK, reason="Deadlock not installed")
needs_full = pytest.mark.skipif(not (DEADLOCK and CS2 and S2V and os.path.isfile(NECRO_VMDL)),
                                reason="needs Deadlock + CS2 tools + Source2Viewer + necro asset")


# --------------------------------------------------------------------------- kv3
def test_kv3_basic_constructs():
    text = (kv3.DEFAULT_HEADER + '\n{\n\t// comment\n\ta = 1\n\tb = 0.000008\n\tc = -1.5e-05\n\td = true\n\te = null\n'
            '\tf = resource:"models/x.vmdl"\n\tg = resource_name:""\n\th = [ 1.0, 2.0, 3.0 ]\n\ti = [  ]\n'
            '\tj = \n\t[\n\t\t"a",\n\t\t{\n\t\t\tk = "v\\"q"\n\t\t},\n\t]\n\tm = """\nline1\nline2\n"""\n'
            '\tblob = #[ 4F 4C FD ]\n\t/* block */ "quoted key" = 3\n}\n')
    doc = kv3.loads(text)
    r = doc.root
    assert r["a"] == 1 and isinstance(r["a"], int)
    assert r["b"] == 0.000008 and r["b"].text == "0.000008"
    assert r["d"] is True and r["e"] is None
    assert r["f"] == kv3.Typed("resource", "models/x.vmdl")
    assert r["h"] == [1.0, 2.0, 3.0] and r["i"] == []
    assert r["j"][1]["k"] == 'v"q'
    assert r["m"] == "line1\nline2"
    assert bytes(r["blob"]) == b"\x4f\x4c\xfd"
    assert r["quoted key"] == 3
    out = kv3.dumps(doc)
    assert "0.000008" in out and "-1.5e-05" in out
    assert kv3.equal(kv3.loads(out), doc)
    assert list(kv3.loads(out).root.keys()) == list(r.keys())


def test_kv3_errors():
    with pytest.raises(kv3.KV3Error):
        kv3.loads(kv3.DEFAULT_HEADER + "\n{ a = ")
    with pytest.raises(kv3.KV3Error):
        kv3.loads(kv3.DEFAULT_HEADER + "\n{ a 1 }")


@needs_necro
def test_kv3_roundtrip_necro():
    with open(NECRO_VMDL, "r", encoding="utf-8", newline="") as f:
        original = f.read()
    doc = kv3.loads(original)
    out = kv3.dumps(doc)
    assert kv3.equal(kv3.loads(out), doc)          # parse -> serialize -> parse
    assert out == original                          # layout is reproduced byte for byte
    assert doc.header == original.splitlines()[0]


# --------------------------------------------------------------------------- vmdl editing
@pytest.fixture(scope="module")
def necro_doc():
    if not os.path.isfile(NECRO_VMDL):
        pytest.skip("necro asset missing")
    return vmdl.load(NECRO_VMDL)


def _strip_meshes(doc):
    """Everything except RenderMeshList / BodyGroupList / LODGroupList."""
    skip = {"RenderMeshList", "BodyGroupList", "LODGroupList"}
    return [c for c in doc.root["rootNode"]["children"] if c["_class"] not in skip]


def test_vmdl_replace_keeps_everything_else(necro_doc):
    doc = copy.deepcopy(necro_doc)
    before = copy.deepcopy(necro_doc)
    names = [n for n, _f in vmdl.list_render_meshes(doc)]
    assert "necro" in names and "head" in names
    rep = vmdl.replace_render_meshes(doc, {"necro": "models/heroes_wip/necro/new_body.dmx",
                                           "head": "models/heroes_wip/necro/new_head.dmx"})
    assert rep == ["necro", "head"]
    d = dict(vmdl.list_render_meshes(doc))
    assert d["necro"].endswith("new_body.dmx") and d["head"].endswith("new_head.dmx")
    assert d["necro_lod1"] == dict(vmdl.list_render_meshes(before))["necro_lod1"]   # LODs untouched ("keep")
    assert kv3.equal(_strip_meshes(doc), _strip_meshes(before))                     # nothing else changed
    assert kv3.equal(vmdl.find_list(doc, "LODGroupList"), vmdl.find_list(before, "LODGroupList"))
    # serialized form still parses and keeps the swap
    again = kv3.loads(kv3.dumps(doc))
    assert kv3.equal(again, doc)
    with pytest.raises(KeyError):
        vmdl.replace_render_meshes(doc, {"nope": "x.dmx"})


def test_vmdl_lod_policies(necro_doc):
    doc = copy.deepcopy(necro_doc)
    vmdl.replace_render_meshes(doc, {"necro": "a.dmx"}, lods="share")
    d = dict(vmdl.list_render_meshes(doc))
    assert d["necro_lod1"] == d["necro_lod2"] == d["necro_lod3"] == "a.dmx"
    assert d["head_lod1"] != "a.dmx"

    doc = copy.deepcopy(necro_doc)
    vmdl.replace_render_meshes(doc, {"necro": "a.dmx"}, lods="remove")
    names = [n for n, _ in vmdl.list_render_meshes(doc)]
    assert not any(n.startswith("necro_lod") for n in names)
    assert "necro_weapon_model_lod1" in names                                        # other meshes keep LODs
    for node in kv3.walk(doc):
        for m in node.get("meshes", []) if isinstance(node.get("meshes"), list) else []:
            assert not m.startswith("necro_lod")
        for r in node.get("mesh_references", []) if isinstance(node.get("mesh_references"), list) else []:
            assert not r["mesh_name"].startswith("necro_lod")


def test_vmdl_remove_and_drop_lods(necro_doc):
    doc = copy.deepcopy(necro_doc)
    gone = vmdl.remove_render_meshes(doc, ["head", "head_ui_grim"])
    assert set(gone) == {"head", "head_ui_grim"}
    refs = [r["mesh_name"] for g in vmdl.find_list(doc, "LODGroupList")["children"] for r in g["mesh_references"]]
    assert "head" not in refs and "head_ui_grim" not in refs and "necro" in refs
    bg = {b["name"]: b for b in vmdl.find_list(doc, "BodyGroupList")["children"]}
    assert all("head" not in c["meshes"] for c in bg["head"]["children"])
    assert [c["name"] for c in bg["head"]["children"]] == ["base", "grim"]           # choices kept (empty)

    doc = copy.deepcopy(necro_doc)
    removed = vmdl.drop_lods(doc)
    assert len(removed) == 12                                                       # 4 meshes x 3 LODs
    assert len(vmdl.find_list(doc, "LODGroupList")["children"]) == 1
    assert len(vmdl.list_render_meshes(doc)) == 5
    assert kv3.equal(kv3.loads(kv3.dumps(doc)), doc)


def test_vmdl_cloth_and_remaps(necro_doc):
    doc = copy.deepcopy(necro_doc)
    chains = vmdl.list_cloth_chains(doc)
    assert len(chains) == 15
    assert vmdl.remove_cloth(doc, chains[:2]) == chains[:2]
    assert len(vmdl.list_cloth_chains(doc)) == 13
    assert any(c["_class"] == "Softbody" for c in doc.root["rootNode"]["children"])
    vmdl.remove_cloth(doc)
    assert not any(c["_class"] == "Softbody" for c in doc.root["rootNode"]["children"])
    grp = vmdl.set_material_remaps(doc, {"a/old.vmat": "a/new.vmat"})
    assert grp["remaps"] == [{"from": "a/old.vmat", "to": "a/new.vmat"}]
    vmdl.set_material_remaps(doc, {"a/old.vmat": "a/newer.vmat"})
    assert len(grp["remaps"]) == 1 and grp["remaps"][0]["to"] == "a/newer.vmat"
    assert kv3.equal(kv3.loads(kv3.dumps(doc)), doc)


# --------------------------------------------------------------------------- vpk
def test_vpk_write_read_verify(tmp_path):
    files = {
        "Models/Heroes_WIP/necro/necro.vmdl_c": b"A" * 10000,
        "models/heroes_wip/necro/materials/x.vmat_c": b"mat",
        "readme": b"",
        "dir\\with\\backslash.vtex_c": bytes(range(256)) * 10,
    }
    out = str(tmp_path / "pak03_dir.vpk")
    vpk.write_vpk(out, files)
    r = vpk.VpkReader(out)
    assert r.version == 2 and len(r) == 4
    assert r.list("models/heroes_wip/necro/") == ["models/heroes_wip/necro/materials/x.vmat_c",
                                                  "models/heroes_wip/necro/necro.vmdl_c"]
    assert r.read("models/heroes_wip/necro/necro.vmdl_c") == b"A" * 10000
    assert r.read("dir/with/backslash.vtex_c") == bytes(range(256)) * 10
    assert r.read("readme") == b""
    assert r.verify() == []
    assert all(e.archive_index == 0x7FFF for e in r.entries.values())
    p = r.extract("models/heroes_wip/necro/materials/x.vmat_c", str(tmp_path / "ex"))
    assert open(p, "rb").read() == b"mat"
    # corruption is detected
    raw = bytearray(open(out, "rb").read())
    raw[-100] ^= 0xFF
    bad = str(tmp_path / "bad_dir.vpk")
    open(bad, "wb").write(bytes(raw))
    assert vpk.VpkReader(bad).verify()


@pytest.mark.skipif(not S2V, reason="Source2Viewer-CLI missing")
def test_vpk_accepted_by_source2viewer(tmp_path):
    from source2_tools.core.pipeline._run import run_tool
    out = str(tmp_path / "pak09_dir.vpk")
    vpk.write_vpk(out, {"models/a/b.vmdl_c": b"x" * 5000, "materials/m.vmat_c": b"y" * 77})
    _c, text = run_tool([S2V, "-i", out, "--vpk_verify"], cwd=str(tmp_path))
    assert "Verified the package" in text
    _c, text = run_tool([S2V, "-i", out, "--vpk_list"], cwd=str(tmp_path))
    assert "models/a/b.vmdl_c" in text and "materials/m.vmat_c" in text


@needs_deadlock
def test_vpk_reads_real_game_pak():
    r = vpk.VpkReader(paths.deadlock_pak01(DEADLOCK))
    assert len(r) > 100000
    data = r.read("models/heroes_wip/necro/necro.vmdl_c", verify=True)
    assert len(data) > 1000000


# --------------------------------------------------------------------------- paths / heroes
def test_vdf_and_settings(tmp_path):
    vdf = '"libraryfolders"\n{\n\t"0"\n\t{\n\t\t"path"\t\t"C:\\\\Program Files (x86)\\\\Steam"\n\t}\n}\n'
    d = paths.parse_vdf(vdf)
    assert d["libraryfolders"]["0"]["path"] == "C:\\Program Files (x86)\\Steam"
    s = paths.Settings(str(tmp_path / "s" / "settings.json"))
    assert s["pak_name"] == ""          # no default slot: pick_pak_name chooses a free one
    s["pak_name"] = "pak05_dir.vpk"
    s.save()
    assert paths.Settings(str(tmp_path / "s" / "settings.json"))["pak_name"] == "pak05_dir.vpk"


@needs_deadlock
def test_discovery():
    assert os.path.isfile(paths.deadlock_pak01(DEADLOCK))
    if CS2:
        assert os.path.isfile(paths.resourcecompiler(CS2))


def test_parse_hero_names():
    txt = '"hero_necro:n" "Graves"\n"hero_necro_search:n" "Graves"\n"hero_necro_sort:n" "Graves"\n"hero_x:n" "X Y"'
    assert heroes.parse_hero_names(txt) == {"hero_necro": "Graves", "hero_x": "X Y"}


@needs_deadlock
def test_list_heroes(tmp_path):
    hs = heroes.list_heroes(DEADLOCK, s2v=S2V, cache_dir=str(tmp_path / "cache"))
    h = heroes.find_hero(hs, "hero_necro")
    assert h is not None and h.display_name == "Graves"
    assert h.model_path == "models/heroes_wip/necro/necro.vmdl_c"
    assert heroes.find_hero(hs, "graves") == h
    assert len(hs) > 20
    # second call is served from the cache
    again = heroes.list_heroes(DEADLOCK, s2v=S2V, cache_dir=str(tmp_path / "cache"))
    assert [x.codename for x in again] == [x.codename for x in hs]


# --------------------------------------------------------------------------- package helpers
GAMEINFO = ("GameInfo\n{\n\tFileSystem\n\t{\n\t\tSearchPaths\n\t\t{\n\t\t\tGame_LowViolence    citadel_lv\n"
            "            Game                citadel\n            Game                core\n\t\t}\n\t}\n}\n")


def test_gameinfo_patch():
    assert not package.addons_searchpath_ok(GAMEINFO)
    patched = package.patch_gameinfo_text(GAMEINFO)
    assert package.addons_searchpath_ok(patched)
    assert patched.index("citadel/addons") < patched.index("Game                citadel\n")
    assert "Write" in patched and package.patch_gameinfo_text(patched) == patched


@needs_deadlock
def test_real_gameinfo_is_patched_readonly():
    # read-only check; ensure_addons_searchpath() is deliberately NOT called on the real file
    assert package.check_addons_searchpath(DEADLOCK)


def test_install_slot_precedes_competing_model(tmp_path):
    model = "models/heroes/test.vmdl_c"
    source = tmp_path / "model.bin"
    source.write_bytes(b"model")
    package.build_vpk({model: str(source)}, str(tmp_path / "pak03_dir.vpk"))
    (tmp_path / "local-abc_pak01_dir.vpk").touch()
    assert package.pick_pak_name(str(tmp_path), model_path=model) == "pak02_dir.vpk"
    assert package.pick_pak_name(str(tmp_path), model_path="another.vmdl_c") == "pak04_dir.vpk"
    (tmp_path / "pak02_dir.vpk").touch()
    with pytest.raises(package.PackageError, match="already replaces"):
        package.pick_pak_name(str(tmp_path), model_path=model)


def test_pak_names_and_uninstall_guard(tmp_path):
    addons = tmp_path / "game" / "citadel" / "addons"
    addons.mkdir(parents=True)
    (addons / "local-abc_pak07_dir.vpk").write_bytes(b"x")
    (addons / "local-def_pak01_dir.vpk").write_bytes(b"x")
    assert package.pick_pak_name(str(addons)) == "pak03_dir.vpk"
    (addons / "pak03_dir.vpk").write_bytes(b"x")
    assert package.pick_pak_name(str(addons)) == "pak04_dir.vpk"
    root = str(tmp_path)
    with pytest.raises(package.PackageError):
        package.uninstall(root, "local-abc_pak07_dir.vpk")
    # a foreign pak (no marker, no record) is never removed or overwritten
    with pytest.raises(package.PackageError):
        package.uninstall(root, "pak03_dir.vpk")
    assert (addons / "pak03_dir.vpk").exists()
    assert (addons / "local-abc_pak07_dir.vpk").exists()
    assert package.uninstall(root, "pak09_dir.vpk") is False


def _tiny_vpk(tmp_path, name, mod_name):
    src = tmp_path / "src.vmdl_c"
    src.write_bytes(b"model")
    return package.build_vpk({"models/x/x.vmdl_c": str(src)}, str(tmp_path / name), mod_name=mod_name)


def test_marker_guards_overwrite_and_uninstall(tmp_path):
    addons = tmp_path / "game" / "citadel" / "addons"
    addons.mkdir(parents=True)
    root = str(tmp_path)
    mine = _tiny_vpk(tmp_path, "built_dir.vpk", "necro_demo")
    assert package.vpk_marker(mine) == "necro_demo"
    (addons / "pak03_dir.vpk").write_bytes(b"someone elses mod")
    with pytest.raises(package.PackageError):
        package.install_vpk(mine, root, name="pak03_dir.vpk", overwrite=True)
    assert (addons / "pak03_dir.vpk").read_bytes() == b"someone elses mod"
    name = package.pick_pak_name(str(addons))
    assert name == "pak04_dir.vpk"
    dst = package.install_vpk(mine, root, name=name)
    assert package.find_installed(root, "necro_demo") == name
    # re-install over our own pak is fine; another mod's marker is not
    package.install_vpk(mine, root, name=name, overwrite=True, mod_name="necro_demo")
    with pytest.raises(package.PackageError):
        package.install_vpk(mine, root, name=name, overwrite=True, mod_name="other_mod")
    assert package.uninstall(root, name) is True
    # a record (size + sha256) also proves ownership of marker-less paks
    (addons / "pak05_dir.vpk").write_bytes(b"old build")
    rec = package.file_fingerprint(str(addons / "pak05_dir.vpk"))
    assert package.uninstall(root, "pak05_dir.vpk", record=rec) is True


def test_ship_list_filters(tmp_path):
    game = tmp_path / "game"
    mdl = game / "models" / "heroes_wip" / "necro"
    (mdl / "materials").mkdir(parents=True)
    (mdl / "necro.vmdl_c").write_bytes(b"m")
    (mdl / "necro.vnmskel_c").write_bytes(b"s")
    (mdl / "materials" / "custom.vmat_c").write_bytes(b"c")
    (mdl / "materials" / "custom_color.vtex_c").write_bytes(b"t")
    outs = [str(mdl / "necro.vnmskel_c"), str(mdl / "materials" / "custom.vmat_c"),
            str(mdl / "materials" / "custom_color.vtex_c")]
    ship = package.build_ship_list(str(game), str(mdl / "necro.vmdl_c"), outs)
    assert sorted(ship) == ["models/heroes_wip/necro/materials/custom.vmat_c",
                            "models/heroes_wip/necro/materials/custom_color.vtex_c",
                            "models/heroes_wip/necro/necro.vmdl_c"]
    with pytest.raises(package.PackageError):
        package.build_vpk({"models/x.vnmskel_c": str(mdl / "necro.vnmskel_c")}, str(tmp_path / "a_dir.vpk"))


def test_find_material_refs(tmp_path):
    f = tmp_path / "m.dmx"
    f.write_bytes(b"\x00\x01models/heroes_wip/necro/materials/necro_upper.vmat\x00junk\x00foo.vmat\x00")
    assert compile_mod.find_material_refs([str(f)]) == ["models/heroes_wip/necro/materials/necro_upper.vmat"]


def test_addon_name_guard():
    with pytest.raises(ValueError):
        compile_mod.check_addon_name("csgo")
    assert compile_mod.check_addon_name("dlblend_x") == "dlblend_x"


# --------------------------------------------------------------------------- integration (slow)
@pytest.mark.slow
@needs_full
def test_integration_stage_compile_package_unmodified_necro(tmp_path):
    res = compile_mod.compile_model(DEADLOCK, CS2, ASSETS, NECRO_REL, addon="dlblend_pipetest")
    assert res.ok, res.errors
    assert res.vmdl_c and res.vmdl_c.endswith("necro.vmdl_c") and os.path.getsize(res.vmdl_c) > 1000000
    assert res.stubs and not res.missing_materials
    assert res.compiled >= 1 and res.failed == 0
    files = package.build_ship_list(res.game_dir, res.vmdl_c, res.custom_outputs, DEADLOCK)
    assert list(files) == ["models/heroes_wip/necro/necro.vmdl_c"]           # no stubs, no vnmskel...
    out = package.build_vpk(files, str(tmp_path / "pak03_dir.vpk"))
    r = vpk.VpkReader(out)
    assert r.list() == ["models/heroes_wip/necro/necro.vmdl_c"] and r.verify() == []
    if S2V:
        from source2_tools.core.pipeline._run import run_tool
        _c, text = run_tool([S2V, "-i", out, "--vpk_verify"], cwd=str(tmp_path))
        assert "Verified the package" in text


@pytest.mark.slow
@needs_full
def test_integration_custom_pbr_material(tmp_path):
    """Decompile a Graves material, recompile it with CS2 rc (Deadlock pbr shader provisioned)."""
    matdir = str(tmp_path / "mats")
    vm = decompile.decompile_materials(DEADLOCK, ["models/heroes_wip/necro/materials/necro_upper.vmat_c"],
                                       matdir, s2v=S2V)
    assert vm and vm[0].endswith("necro_upper.vmat")
    rel = "models/heroes_wip/necro/materials/necro_upper.vmat"
    res = compile_mod.compile_model(DEADLOCK, CS2, ASSETS, NECRO_REL, addon="dlblend_pipetest",
                                    custom_materials=[rel], material_dir=matdir)
    assert res.ok, res.errors
    shipped = package.build_ship_list(res.game_dir, res.vmdl_c, res.custom_outputs, DEADLOCK)
    assert "models/heroes_wip/necro/materials/necro_upper.vmat_c" in shipped
    assert any(k.endswith(".vtex_c") for k in shipped)
    assert all(not k.endswith((".vnmskel_c", ".vdata_c")) for k in shipped)
    # the shader files were provisioned, and without the empty pbr.ini that breaks lookup
    shdir = os.path.join(res.game_dir, "shaders", "vfx")
    assert os.path.isfile(os.path.join(shdir, "pbr_pc_50_features.vcs"))
    assert not os.path.exists(os.path.join(shdir, "pbr.ini"))
