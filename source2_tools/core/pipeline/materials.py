"""Write Deadlock hero materials (.vmat, shader ``pbr.vfx`` with NPR lighting) for custom models.

Template derived from a decompiled stock hero material (Graves ``necro_upper.vmat``).  Texture slots
without an image get constant values (``"[r g b a]"`` syntax is accepted by the compiler for any
Texture* input), so a material only needs an albedo to compile.

The compiler packs color+metalness and normal+roughness into its own vtex_c files; images may be
png/tga/psd and are referenced content-relative.
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from typing import Dict, Optional

__all__ = ["HeroMaterial", "write_vmat", "sanitize_name", "material_from_vmt"]


def sanitize_name(name: str) -> str:
    """Engine-safe lowercase file stem (spaces/punctuation -> underscore)."""
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", name.strip()).strip("_").lower()
    return s or "material"


@dataclass
class HeroMaterial:
    name: str
    color: str = ""                 # absolute path of albedo image (alpha used by alpha test)
    color_value: tuple = ()         # (r, g, b) constant albedo (0..1) used when there is no color image
    normal: str = ""                # absolute path of tangent-space normal map (optional)
    roughness: float = 0.75
    metalness: float = 0.0
    alpha_test: bool = False
    double_sided: bool = False
    self_illum: str = ""            # optional emissive mask image
    outline_tint: tuple = (0.05, 0.03, 0.05)
    outline_mask: float = 0.85
    rim_light: float = 0.15
    shadow_from_color: bool = True  # use albedo as NPR transmissive (shadow) colour
    extra: Dict[str, str] = field(default_factory=dict)


def _vec(v, w=0.0):
    return "[%s %s %s %s]" % tuple("%.6g" % c for c in (v[0], v[1], v[2], w))


def _const(x):
    return _vec((x, x, x))


def write_vmat(mat: HeroMaterial, content_root: str, material_dir_rel: str) -> str:
    """Write ``<content_root>/<material_dir_rel>/<name>.vmat`` and copy its images next to it.

    Returns the content-relative vmat path (forward slashes), e.g.
    ``models/heroes_wip/necro/materials/custom/body.vmat``.
    """
    material_dir_rel = material_dir_rel.replace("\\", "/").strip("/")
    stem = sanitize_name(mat.name)
    out_dir = os.path.join(content_root, *material_dir_rel.split("/"))
    os.makedirs(out_dir, exist_ok=True)

    def place(src: str, suffix: str) -> str:
        ext = os.path.splitext(src)[1].lower() or ".png"
        dst_name = "%s_%s%s" % (stem, suffix, ext)
        dst = os.path.join(out_dir, dst_name)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)
        return "%s/%s" % (material_dir_rel, dst_name)

    p = [("shader", "pbr.vfx"),
         ("F_SOLID_COLOR_OUTLINE", "1"),
         ("F_USE_NPR_LIGHTING", "1"),
         ("F_USE_STATUS_EFFECTS_PROXY", "1")]
    if mat.alpha_test:
        p.append(("F_ALPHA_TEST", "1"))
    if mat.double_sided:
        p.append(("F_RENDER_BACKFACES", "1"))
    if mat.self_illum:
        p.append(("F_SELF_ILLUM", "1"))
    p += [
        ("g_bMaskColorTint1", "1"),
        ("g_flHighlightAOStrength1", "1.0"),
        ("g_flHighlightNormalStrength1", "64.0"),
        ("g_flHighlightRadius1", "256.0"),
        ("g_flHighlightTintBrightness1", "1.0"),
        ("g_fVertexColorStrength1", "1.0"),
        ("g_vAlbedoContrastSaturationBrightness1", "[1.0 1.0 1.0 0.0]"),
        ("g_vColorTint1", "[1.0 1.0 1.0 0.0]"),
        ("g_vHighlightPositionWs1", "[0.0 0.0 72.0 0.0]"),
        ("g_vHighlightTint1", "[1.0 1.0 1.0 0.0]"),
        ("g_vSolidOutlineTint", _vec(mat.outline_tint)),
        ("TextureNprOutlineMask1", _const(mat.outline_mask)),
        ("TextureRimLightMask1", _const(mat.rim_light)),
        ("TextureAmbientOcclusion1", "[1.0 1.0 1.0 0.0]"),
        ("TextureMetalness1", _const(mat.metalness)),
        ("TextureRoughness1", _const(mat.roughness)),
        ("TextureTintMask1", "[0.0 0.0 0.0 0.0]"),
    ]
    color_rel = place(mat.color, "color") if mat.color else ""
    const = _vec(tuple(mat.color_value)[:3]) if len(mat.color_value) >= 3 else "[0.8 0.8 0.8 0.0]"
    p.append(("TextureColor1", color_rel or const))
    if mat.normal:
        p.append(("TextureNormal1", place(mat.normal, "normal")))
    else:
        p.append(("TextureNormal1", "materials/default/default_normal.tga"))
    if mat.shadow_from_color and color_rel:
        p.append(("TextureNprTramsissiveColor1", color_rel))  # (sic) Valve's parameter spelling
    if mat.self_illum:
        p.append(("TextureSelfIllumMask1", place(mat.self_illum, "selfillum")))
    p += list(mat.extra.items())

    lines = ['"Layer0"', "{"]
    lines += ['\t"%s"\t"%s"' % (k, v) for k, v in p]
    lines.append("}")
    rel = "%s/%s.vmat" % (material_dir_rel, stem)
    with open(os.path.join(content_root, *rel.split("/")), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return rel


def material_from_vmt(name: str, vmt_path: str, materials_root: str, png_dir: str) -> HeroMaterial:
    """Build a HeroMaterial from a Source 1 VMT (converting its VTFs to PNG into ``png_dir``)."""
    from ..formats import vmt as vmt_mod

    tex = vmt_mod.resolve_textures(vmt_path, materials_root, png_dir)
    info = vmt_mod.read_vmt(vmt_path)
    params = info.get("params", {}) if isinstance(info, dict) else {}
    flags = vmt_mod.material_flags(info) if hasattr(vmt_mod, "material_flags") else {}

    def flag(*keys):
        for k in keys:
            v = flags.get(k) if isinstance(flags, dict) else None
            if v is None:
                v = params.get("$" + k)
            if str(v).strip() not in ("", "0", "None", "False"):
                return True
        return False

    return HeroMaterial(
        name=name,
        color=tex.get("color", ""),
        normal=tex.get("normal", ""),
        alpha_test=flag("alphatest", "translucent"),
        double_sided=flag("nocull"),
        self_illum=tex.get("emissive", "") if flag("selfillum") else "",
    )
