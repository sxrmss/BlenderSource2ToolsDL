"""Pure helpers of the Textures & UVs tab (no Maya)."""
import os
import struct
import zlib

from source2_tools.core.pipeline import texcheck as tc
from source2_tools.core.pipeline.materials import HeroMaterial, sanitize_name, write_vmat


def _png(path, w, h, ctype=6):
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
                + chunk(b"IEND", b""))
    return str(path)


def test_png_info_and_alpha(tmp_path):
    a = _png(tmp_path / "a.png", 100, 60, 6)
    b = _png(tmp_path / "b.png", 64, 64, 2)
    ia, ib = tc.image_info(a), tc.image_info(b)
    assert (ia["width"], ia["height"], ia["alpha"]) == (100, 60, True)
    assert (ib["width"], ib["height"], ib["alpha"]) == (64, 64, False)


def test_tga_psd_headers(tmp_path):
    p = tmp_path / "x.tga"
    p.write_bytes(bytes([0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0]) + struct.pack("<HH", 256, 128) + bytes([32, 8]))
    i = tc.image_info(str(p))
    assert (i["width"], i["height"], i["alpha"]) == (256, 128, True)
    q = tmp_path / "x.psd"
    q.write_bytes(b"8BPS" + struct.pack(">H", 1) + b"\0" * 6 + struct.pack(">HIIHH", 4, 512, 1024, 8, 3))
    i = tc.image_info(str(q))
    assert (i["width"], i["height"], i["alpha"]) == (1024, 512, True)


def test_texture_issues(tmp_path):
    assert tc.texture_issues("", role="color")[0][0] == "warn"
    assert tc.texture_issues(str(tmp_path / "nope.png"))[0][0] == "error"
    npot = _png(tmp_path / "npot.png", 100, 60)
    assert any("power-of-two" in m for _l, m in tc.texture_issues(npot))
    ok = _png(tmp_path / "ok.png", 256, 256)
    assert tc.texture_issues(ok) == []
    big = _png(tmp_path / "big.png", 8192, 8192)
    assert any("4096" in m for _l, m in tc.texture_issues(big))
    ex = tmp_path / "t.exr"
    ex.write_bytes(b"x" * 32)
    assert tc.texture_issues(str(ex))[0][0] == "warn"
    weird = tmp_path / "t.xyz"
    weird.write_bytes(b"x")
    assert tc.texture_issues(str(weird))[0][0] == "error"


def test_polygon_and_flags():
    ccw = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert tc.polygon_area(ccw) == 1.0
    assert tc.polygon_area(ccw[::-1]) == -1.0
    assert tc.uv_face_flags(ccw) == set()
    assert tc.uv_face_flags(ccw[::-1]) == {"flipped"}
    assert tc.uv_face_flags([(0, 0), (0.5, 0.5), (1, 1)]) == {"zero"}
    assert "outside" in tc.uv_face_flags([(0, 0), (1.5, 0), (1.5, 1)])
    assert tc.uv_face_flags([(0, 0), (1, 0), (1, 1)]) == set()


def test_overlap_between_shells():
    a = [(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)]
    b = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]
    c = [(0.6, 0.6), (0.9, 0.6), (0.9, 0.9), (0.6, 0.9)]
    got = tc.overlapping_faces([("a", 0, a), ("b", 1, b), ("c", 2, c)])
    assert got == {"a", "b", "c"} or got == {"a", "b"}
    assert "c" not in tc.overlapping_faces([("a", 0, a), ("c", 2, c)])
    # same shell never overlaps itself
    assert tc.overlapping_faces([("a", 0, a), ("b", 0, b)]) == set()


def test_checker_png(tmp_path):
    p = tc.write_checker_png(str(tmp_path / "c.png"), 64, 8)
    i = tc.image_info(p)
    assert (i["width"], i["height"]) == (64, 64)


def test_settings_table_matches_material_defaults():
    m = HeroMaterial(name="x")
    assert tc.S2_SETTINGS["s2_roughness"][1] == m.roughness
    assert tc.S2_SETTINGS["s2_metalness"][1] == m.metalness
    assert tc.S2_SETTINGS["s2_outline_strength"][1] == m.outline_mask
    assert tc.S2_SETTINGS["s2_rim_light"][1] == m.rim_light
    assert tuple(tc.S2_SETTINGS["s2_outline_tint"][1]) == tuple(m.outline_tint)


def test_vmat_carries_settings(tmp_path):
    m = HeroMaterial(name="Hair Cards", roughness=0.3, metalness=0.4, outline_tint=(0.2, 0.1, 0.0),
                     outline_mask=0.5, rim_light=0.6, alpha_test=True, double_sided=True)
    rel = write_vmat(m, str(tmp_path), "models/x/materials/mod")
    txt = (tmp_path / rel).read_text()
    assert rel.endswith("/hair_cards.vmat") and sanitize_name("Hair Cards") == "hair_cards"
    assert '"TextureRoughness1"\t"[0.3 0.3 0.3 0]"' in txt
    assert '"TextureMetalness1"\t"[0.4 0.4 0.4 0]"' in txt
    assert '"g_vSolidOutlineTint"\t"[0.2 0.1 0 0]"' in txt
    assert '"TextureNprOutlineMask1"\t"[0.5 0.5 0.5 0]"' in txt
    assert '"TextureRimLightMask1"\t"[0.6 0.6 0.6 0]"' in txt
    assert '"F_ALPHA_TEST"' in txt and '"F_RENDER_BACKFACES"' in txt
