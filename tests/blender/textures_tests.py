"""bl.textures / bl.materials_export: material table, texture hookup, s2 settings, vmat export, UV checks/snapshot."""
import os
import shutil
import struct
import tempfile
import unittest
import zlib

import bpy

from source2_tools.bl import importer, materials_export as mx, textures as tx


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def write_png(path, w=4, h=4, alpha_fn=None):
    rows = b""
    for y in range(h):
        rows += b"\x00"
        for x in range(w):
            a = alpha_fn(x, y) if alpha_fn else 255
            rows += bytes((200, 120, 60, a))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return path


def plane(name="plane", uvs=True):
    """2x2 grid of quads (faces 0..3) with per-face-corner UVs = vertex xy."""
    verts = [(x * 0.5, y * 0.5, 0.0) for y in range(3) for x in range(3)]
    faces = []
    for y in range(2):
        for x in range(2):
            a = y * 3 + x
            faces.append((a, a + 1, a + 4, a + 3))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    if uvs:
        layer = me.uv_layers.new(name="UVMap")
        for p in me.polygons:
            for li in p.loop_indices:
                co = me.vertices[me.loops[li].vertex_index].co
                layer.data[li].uv = (co.x, co.y)
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def new_material(name, color_path=None):
    m = bpy.data.materials.new(name)
    if color_path:
        tx.set_color_texture(m, color_path)
    return m


def assign(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat


def face_uvs(obj, fi):
    me = obj.data
    layer = me.uv_layers[0]
    return [layer.data[li] for li in me.polygons[fi].loop_indices]


def approx(a, b, tol):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


class TexturesTests(unittest.TestCase):
    def setUp(self):
        reset()
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _by_code(self, items):
        return {i.code: i for i in items}

    def test_uv_checks_flipped_outside_zero_missing(self):
        t = plane()
        base = self._by_code(tx.check_uvs([t]))
        for code in ("no_uvs", "flipped", "outside_0_1", "zero_area", "multi_uv_sets", "overlap"):
            self.assertEqual(base[code].level, "ok", code)
        for d in face_uvs(t, 0):                     # mirror face 0 in U about its centre
            d.uv = (0.5 - d.uv[0], d.uv[1])
        for d in face_uvs(t, 1):                     # move face 1 three tiles to the right
            d.uv = (d.uv[0] + 3.0, d.uv[1])
        for d in face_uvs(t, 2):                     # collapse face 2
            d.uv = (0.25, 0.75)
        res = self._by_code(tx.check_uvs([t]))
        self.assertIn(1, res["outside_0_1"].items[t.name])
        self.assertIn(0, res["flipped"].items[t.name])
        self.assertIn(2, res["zero_area"].items[t.name])
        bare = plane("bare", uvs=False)
        res = self._by_code(tx.check_uvs([t, bare]))
        self.assertEqual(res["no_uvs"].level, "error")
        self.assertEqual(res["no_uvs"].items, {"bare": [0, 1, 2, 3]})
        self.assertEqual(tx.select_items([res["zero_area"]]), 1)
        self.assertEqual([p.index for p in t.data.polygons if p.select], [2])

    def test_uv_overlap_and_multiple_sets(self):
        a = plane("a")
        for p in a.data.polygons:                    # cut every face into its own shell (shrink about centre)
            ds = face_uvs(a, p.index)
            cx = sum(d.uv[0] for d in ds) / 4.0
            cy = sum(d.uv[1] for d in ds) / 4.0
            for d in ds:
                d.uv = (cx + (d.uv[0] - cx) * 0.9, cy + (d.uv[1] - cy) * 0.9)
        assign(a, new_material("m"))
        res = self._by_code(tx.check_uvs([a]))
        self.assertEqual(res["overlap"].level, "ok")
        f0, f3 = face_uvs(a, 0), face_uvs(a, 3)
        du = f3[0].uv[0] - f0[0].uv[0] + 0.01
        dv = f3[0].uv[1] - f0[0].uv[1] + 0.01
        for d in f0:
            d.uv = (d.uv[0] + du, d.uv[1] + dv)
        res = self._by_code(tx.check_uvs([a]))
        self.assertEqual(res["overlap"].level, "info")
        self.assertGreaterEqual(res["overlap"].count, 2)
        a.data.uv_layers.new(name="uvSet2")
        self.assertEqual(self._by_code(tx.check_uvs([a]))["multi_uv_sets"].level, "info")

    def test_texture_checks(self):
        t = plane()
        m = assign(t, new_material("texMat"))
        tx.set_color_texture(m, os.path.join(self.tmp, "gone.png"))
        items = tx.check_textures([t])
        self.assertTrue(any(i.level == "error" and "missing" in i.title for i in items), items)
        p = write_png(os.path.join(self.tmp, "npot.png"), 6, 4, alpha_fn=lambda x, y: 0 if x < 3 else 255)
        tx.set_color_texture(m, p)
        items = tx.check_textures([t])
        self.assertTrue(any("power-of-two" in i.title for i in items))
        self.assertTrue(any(i.code == "tex_alpha" and "alpha test on" in i.title for i in items))
        mx.set_s2_setting(m, "s2_alpha_test", False)
        items = tx.check_textures([t])
        self.assertTrue(any(i.code == "tex_alpha" and "NOT used" in i.title for i in items))
        opaque = write_png(os.path.join(self.tmp, "opaque.png"), 4, 4)
        tx.set_color_texture(m, opaque)
        mx.set_s2_setting(m, "s2_alpha_test", True)
        items = tx.check_textures([t])
        self.assertTrue(any(i.code == "tex_alpha" and i.level == "warn" for i in items))
        flat = plane("flat")
        assign(flat, new_material("flatMat"))
        self.assertTrue(any(i.code == "tex_none" for i in tx.check_textures([flat])))

    def test_material_table_assign_rename_select(self):
        t = plane()
        sh = tx.assign_new_material("Face Skin!", faces={t.name: [0, 1]})
        self.assertEqual(sh["s2_material_name"], "Face Skin!")
        by = {r.material.name: r for r in tx.list_materials([t])}
        self.assertEqual(by[sh.name].engine_name, "face_skin")
        self.assertEqual(by[sh.name].face_count, 2)
        self.assertEqual(sum(r.face_count for r in by.values()), 2)   # the other faces have no material
        other = tx.assign_new_material("rest", faces={t.name: [2, 3]})
        self.assertEqual(sum(r.face_count for r in tx.list_materials([t])), 4)
        name2, eng = tx.rename_material(sh, "Arm Plate")
        self.assertEqual(eng, "arm_plate")
        self.assertEqual(name2, "Arm_Plate")
        r = [x for x in tx.list_materials([t]) if x.material == sh][0]
        self.assertEqual(r.engine_name, "arm_plate")
        self.assertEqual(tx.select_material_faces([r]), 2)
        self.assertEqual([p.index for p in t.data.polygons if p.select], [0, 1])
        col = write_png(os.path.join(self.tmp, "c.png"))
        nrm = write_png(os.path.join(self.tmp, "n.png"))
        f1 = tx.set_color_texture(sh, nrm)
        f2 = tx.set_color_texture(sh, col)
        self.assertEqual(f1, f2)
        tx.set_normal_texture(sh, nrm)
        r = [x for x in tx.list_materials([t]) if x.material == sh][0]
        self.assertTrue(r.color_path.endswith("c.png") and r.normal_path.endswith("n.png"), (r.color_path,
                                                                                             r.normal_path))
        hm, _w = mx.material_from_shader(sh)
        self.assertTrue(hm.color.endswith("c.png") and hm.normal.endswith("n.png"))
        self.assertEqual(tx.reload_texture(sh), 2)
        tx.clear_normal_texture(sh)
        r = [x for x in tx.list_materials([t]) if x.material == sh][0]
        self.assertEqual(r.normal_path, "")
        self.assertEqual(mx.material_from_shader(sh)[0].normal, "")
        self.assertIsNotNone(other)

    def test_selected_faces_object_mode(self):
        t = plane()
        t.select_set(True)
        self.assertEqual(tx.selected_faces(), {t.name: [0, 1, 2, 3]})
        m = tx.assign_new_material("whole")
        self.assertEqual([r.face_count for r in tx.list_materials([t]) if r.material == m], [4])

    def test_checker_toggle_restores_exactly(self):
        col = write_png(os.path.join(self.tmp, "c.png"))
        a = new_material("withTex", col)
        b = new_material("flat")
        bsdf = mx.surface_shader(b)
        bsdf.inputs["Base Color"].default_value = (0.25, 0.5, 0.75, 1.0)
        node = mx.color_image_node(a)
        before = node.image.filepath
        self.assertFalse(tx.checker_active([a, b]))
        self.assertEqual(tx.checker_on([a, b]), 2)
        self.assertTrue(tx.checker_active([a, b]))
        self.assertIn("uv_checker", node.image.filepath)
        self.assertTrue(mx.material_from_shader(a)[0].color.endswith("c.png"))
        self.assertEqual(mx.material_from_shader(b)[0].color, "")
        self.assertTrue(bsdf.inputs["Base Color"].is_linked)
        tx.checker_off([a, b])
        self.assertFalse(tx.checker_active())
        self.assertEqual(node.image.filepath, before)
        self.assertFalse(bsdf.inputs["Base Color"].is_linked)
        self.assertTrue(approx(bsdf.inputs["Base Color"].default_value, (0.25, 0.5, 0.75), 1e-6))
        self.assertFalse([n for n in b.node_tree.nodes if n.bl_idname == "ShaderNodeTexImage"])

    def test_uv_snapshot(self):
        t = plane()
        assign(t, new_material("snap"))
        rows = tx.list_materials([t])
        path = tx.uv_snapshot(rows[0], os.path.join(self.tmp, "uv"), size=256, antialias=True)
        self.assertTrue(path.endswith("snap_uv.png"))
        self.assertGreater(os.path.getsize(path), 100)
        img = bpy.data.images.load(path)
        self.assertEqual(tuple(img.size), (256, 256))
        px = list(img.pixels)
        alpha = px[3::4]
        self.assertGreater(sum(1 for a in alpha if a > 0.2), 256)       # edges drawn
        self.assertLess(sum(1 for a in alpha if a > 0.2), 256 * 256 // 4)
        mid = (128 * 256 + 128) * 4 + 3        # u = v = 0.5 is on the grid's centre lines
        self.assertGreater(px[mid], 0.2)
        p2 = tx.uv_snapshot([t], os.path.join(self.tmp, "whole.png"), size=64, antialias=False, line_color="red")
        self.assertTrue(os.path.isfile(p2))

    def test_hero_texture_lookup(self):
        """load_hero_textures with an already extracted hero_materials folder (no game needed)."""
        from source2_tools.core import scene as S
        ws = os.path.join(self.tmp, "ws")
        sc = S.Scene(meshes=[S.Mesh("body", positions=[(0, 0, 0), (1, 0, 0), (0, 1, 0)], faces=[(0, 1, 2)],
                                    face_materials=[0], uvs=[(0, 0), (1, 0), (0, 1)])],
                     materials=[S.Material("skin", "models/heroes_wip/zz/materials/skin.vmat")])
        res = importer.import_scene(sc, {"name": "zz_hero", "kind": "hero"})
        col = res["collection"]
        col["s2_hero_codename"] = "zz"
        col["s2_workspace"] = ws
        hd = os.path.join(ws, "zz", "decompiled")
        col["s2_hero_dir"] = hd
        col["s2_vmdl"] = os.path.join(hd, "models", "heroes_wip", "zz", "zz.vmdl")
        folder = tx.hero_texture_dir(col)
        self.assertEqual(os.path.normcase(folder), os.path.normcase(os.path.join(ws, "zz", "hero_materials")))
        md = os.path.join(folder, "models", "heroes_wip", "zz", "materials")
        os.makedirs(md)
        write_png(os.path.join(md, "skin_color.png"))
        with open(os.path.join(md, "skin.vmat"), "w") as f:
            f.write('"Layer0"\n{\n\t"TextureColor1"\t"models/heroes_wip/zz/materials/skin_color.png"\n}\n')
        self.assertEqual([s for s, _p in tx.hero_texture_files(col)], ["skin"])
        out = tx.load_hero_textures(col)
        self.assertEqual(len(out["assigned"]), 1)
        self.assertEqual(out["missing"], [])
        self.assertTrue(mx.color_image_node(res["materials"][0]).image.filepath.endswith("skin_color.png"))
        self.assertEqual(tx.resolve_meshes("hero"), res["meshes"])

    def test_convert_to_png(self):
        src = write_png(os.path.join(self.tmp, "src.png"), 8, 8)
        img = bpy.data.images.load(src)
        _ = img.pixels[0]
        img.filepath_raw = os.path.join(self.tmp, "src.tga")
        img.file_format = "TARGA"
        img.save()
        dst = tx.convert_to_png(os.path.join(self.tmp, "src.tga"), os.path.join(self.tmp, "out"))
        self.assertTrue(dst.endswith("src.png") and os.path.isfile(dst))

    def test_open_uv_editor_headless(self):
        self.assertIsNone(tx.open_uv_editor([plane()]))


class MaterialsExportTests(unittest.TestCase):
    def setUp(self):
        reset()
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_color_and_normal_map(self):
        col = write_png(os.path.join(self.tmp, "skin_color.png"))
        nrm = write_png(os.path.join(self.tmp, "skin_normal.png"))
        m = new_material("skinMat", col)
        tx.set_normal_texture(m, nrm)
        hm, warns = mx.material_from_shader(m)
        self.assertEqual(os.path.normcase(hm.color), os.path.normcase(os.path.normpath(col)))
        self.assertEqual(os.path.normcase(hm.normal), os.path.normcase(os.path.normpath(nrm)))
        self.assertFalse(hm.alpha_test)
        self.assertEqual(warns, [])
        self.assertEqual(hm.name, "skinmat")

    def test_alpha_connected_and_cutout_texture(self):
        cut = write_png(os.path.join(self.tmp, "leaf.png"), alpha_fn=lambda x, y: 0 if x < 2 else 255)
        self.assertEqual(mx.image_alpha_info(cut), (True, True))
        m = new_material("leaf", cut)
        self.assertTrue(mx.material_from_shader(m)[0].alpha_test)       # alpha channel is a cut-out mask
        opaque = write_png(os.path.join(self.tmp, "solid.png"))
        self.assertEqual(mx.image_alpha_info(opaque), (False, False))
        soft = write_png(os.path.join(self.tmp, "soft.png"), 8, 8, alpha_fn=lambda x, y: 100 + x * 10)
        self.assertEqual(mx.image_alpha_info(soft), (True, False))       # gloss-like alpha, not a mask
        m2 = new_material("solid", opaque)
        self.assertFalse(mx.material_from_shader(m2)[0].alpha_test)
        node = mx.color_image_node(m2)
        m2.node_tree.links.new(node.outputs["Alpha"], mx.surface_shader(m2).inputs["Alpha"])
        self.assertTrue(mx.material_from_shader(m2)[0].alpha_test)      # connected transparency

    def test_alpha_auto_vs_forced(self):
        opaque = write_png(os.path.join(self.tmp, "o.png"))
        cut = write_png(os.path.join(self.tmp, "k.png"), alpha_fn=lambda x, y: 0 if x < 2 else 255)
        m = new_material("af", opaque)
        self.assertFalse(mx.material_from_shader(m)[0].alpha_test)
        mx.set_s2_setting(m, "s2_alpha_test", True)
        hm, w = mx.material_from_shader(m)
        self.assertTrue(hm.alpha_test)
        self.assertTrue(any("no transparent pixels" in x for x in w))
        tx.set_color_texture(m, cut)
        mx.set_s2_setting(m, "s2_alpha_test", None)
        self.assertTrue(mx.material_from_shader(m)[0].alpha_test)
        mx.set_s2_setting(m, "s2_alpha_test", False)
        self.assertFalse(mx.material_from_shader(m)[0].alpha_test)

    def test_constant_color_metal_roughness(self):
        m = new_material("flat")
        bsdf = mx.surface_shader(m)
        bsdf.inputs["Base Color"].default_value = (0.25, 0.5, 0.75, 1.0)
        hm, warns = mx.material_from_shader(m)
        self.assertEqual(hm.color, "")
        self.assertEqual(tuple(round(c, 3) for c in hm.color_value), (0.25, 0.5, 0.75))
        self.assertAlmostEqual(hm.roughness, 0.75)               # Blender's default 0.5 is not taken
        self.assertEqual(warns, [])
        bsdf.inputs["Metallic"].default_value = 0.6
        bsdf.inputs["Roughness"].default_value = 0.3
        hm, _w = mx.material_from_shader(m)
        self.assertAlmostEqual(hm.metalness, 0.6, places=4)
        self.assertAlmostEqual(hm.roughness, 0.3, places=4)

    def test_missing_texture_warns(self):
        m = new_material("gone", os.path.join(self.tmp, "nope.png"))
        hm, warns = mx.material_from_shader(m)
        self.assertEqual(hm.color, "")
        self.assertTrue(any("missing on disk" in w for w in warns), warns)

    def test_settings_flow_into_hero_material(self):
        m = new_material("flow")
        hm, _w = mx.material_from_shader(m)
        self.assertAlmostEqual(hm.roughness, 0.75)
        self.assertAlmostEqual(hm.metalness, 0.0)
        self.assertEqual(tuple(hm.outline_tint), (0.05, 0.03, 0.05))
        self.assertAlmostEqual(hm.outline_mask, 0.85)
        self.assertAlmostEqual(hm.rim_light, 0.15)
        self.assertFalse(hm.alpha_test or hm.double_sided or hm.self_illum)
        mask = write_png(os.path.join(self.tmp, "glow.png"))
        for k, v in (("s2_roughness", 0.2), ("s2_metalness", 0.9), ("s2_outline_tint", (0.5, 0.25, 0.125)),
                     ("s2_outline_strength", 0.4), ("s2_rim_light", 0.6), ("s2_double_sided", True),
                     ("s2_self_illum", mask)):
            mx.set_s2_setting(m, k, v)
        got = mx.get_s2_settings(m)
        self.assertIsNone(got["s2_alpha_test"])
        self.assertEqual(got["s2_double_sided"], True)
        hm, _w = mx.material_from_shader(m)
        self.assertAlmostEqual(hm.roughness, 0.2)
        self.assertAlmostEqual(hm.metalness, 0.9)
        self.assertTrue(approx(hm.outline_tint, (0.5, 0.25, 0.125), 1e-6))
        self.assertAlmostEqual(hm.outline_mask, 0.4, places=5)
        self.assertAlmostEqual(hm.rim_light, 0.6, places=5)
        self.assertTrue(hm.double_sided)
        self.assertEqual(os.path.normcase(hm.self_illum), os.path.normcase(os.path.normpath(mask)))
        mx.set_s2_setting(m, "s2_roughness", 7.0)                 # clamped to the range
        self.assertAlmostEqual(mx.get_s2_settings(m)["s2_roughness"], 1.0)
        mx.set_s2_setting(m, "s2_roughness", None)
        self.assertAlmostEqual(mx.material_from_shader(m)[0].roughness, 0.75)
        with self.assertRaises(KeyError):
            mx.set_s2_setting(m, "s2_bogus", 1)
        mx.clear_s2_settings(m)
        self.assertTrue(all(v is None for v in mx.get_s2_settings(m).values()))

    def test_export_writes_vmat_and_tags_path(self):
        col = write_png(os.path.join(self.tmp, "c.png"))
        cube = plane("cube")
        m = assign(cube, new_material("MyMat", col))
        mx.set_s2_setting(m, "s2_roughness", 0.1)
        mx.set_s2_setting(m, "s2_outline_tint", (1.0, 0.0, 0.0))
        out = os.path.join(self.tmp, "content")
        logs = []
        written = mx.export_materials([cube], out, "models/heroes_wip/zz/materials/mod", logs.append)
        rel = written["MyMat"]
        self.assertEqual(rel, "models/heroes_wip/zz/materials/mod/mymat.vmat")
        self.assertEqual(m["s2_material_path"], rel)
        txt = open(os.path.join(out, *rel.split("/"))).read()
        self.assertIn('"TextureColor1"\t"models/heroes_wip/zz/materials/mod/mymat_color.png"', txt)
        self.assertIn('"TextureRoughness1"\t"[0.1 0.1 0.1 0]"', txt)
        self.assertIn('"g_vSolidOutlineTint"\t"[1 0 0 0]"', txt)
        self.assertTrue(os.path.isfile(os.path.join(out, "models", "heroes_wip", "zz", "materials", "mod",
                                                    "mymat_color.png")))
        self.assertTrue(any("mymat.vmat" in x for x in logs))

    def test_unique_stems_and_imported_names(self):
        a = plane("a")
        m1 = assign(a, new_material("Body"))
        b = plane("b")
        m2 = assign(b, new_material("body_mat"))
        m3 = bpy.data.materials.new("x")
        m3[importer.MAT_NAME] = "Hero Skin"
        self.assertEqual(mx.shader_material_name(m2), "body")
        self.assertEqual(mx.shader_material_name(m3), "Hero Skin")
        paths = mx.assign_material_paths([m1, m2], "materials/mod")
        self.assertEqual(sorted(paths.values()), ["materials/mod/body.vmat", "materials/mod/body_2.vmat"])
        self.assertEqual(list(mx.materials_of_meshes([a, b])), [m1, m2])
