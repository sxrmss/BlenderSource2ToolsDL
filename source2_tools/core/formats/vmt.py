"""Valve Material Type (.vmt, KeyValues1 text) parser and texture resolver.

Public API:
    parse_vmt(text_or_path) -> dict   {"shader": str, "params": {lowercase key: value}}  (nested blocks -> dict)
    read_vmt(path) -> dict            same, from file
    resolve_textures(vmt_path, materials_root, out_dir) -> {"color": png, "normal": png, ...}
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional

from . import vtf

__all__ = ["parse_vmt", "read_vmt", "resolve_textures", "TEXTURE_ROLES"]

# VMT parameter -> scene.Material texture role
TEXTURE_ROLES = {
    "$basetexture": "color",
    "$bumpmap": "normal",
    "$normalmap": "normal",
    "$phongexponenttexture": "phong_exponent",
    "$envmapmask": "envmask",
    "$selfillummask": "emissive",
    "$lightwarptexture": "lightwarp",
    "$detail": "detail",
    "$basetexture2": "color2",
    "$blendmodulatetexture": "blend",
}


def _tokenize(text: str):
    """Yield tokens: '{', '}', or ('s', string)."""
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in " \t\r\n,":
            i += 1
        elif c == "/" and text[i:i + 2] == "//":
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif c in "{}":
            yield c
            i += 1
        elif c == '"':
            j = i + 1
            buf = []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n and text[j + 1] in '"\\':
                    j += 1
                buf.append(text[j])
                j += 1
            yield ("s", "".join(buf))
            i = j + 1
        else:
            j = i
            while j < n and text[j] not in " \t\r\n{}\"" and text[j:j + 2] != "//":
                j += 1
            if j == i:
                j = i + 1
            yield ("s", text[i:j])
            i = j


def _parse_block(toks: List, pos: int):
    """Parse key/value pairs until '}' or end; returns (dict, new_pos)."""
    out: Dict[str, object] = {}
    n = len(toks)
    while pos < n:
        t = toks[pos]
        if t == "}":
            return out, pos + 1
        if t == "{":  # stray
            pos += 1
            continue
        key = t[1].lower()
        pos += 1
        if pos >= n:
            break
        nxt = toks[pos]
        if nxt == "{":
            sub, pos = _parse_block(toks, pos + 1)
            out[key] = sub
        elif nxt == "}":
            break
        else:
            out[key] = nxt[1]
            pos += 1
    return out, pos


def parse_vmt(text_or_path: str) -> dict:
    text = text_or_path
    if "\n" not in text and "{" not in text and os.path.isfile(text_or_path):
        return read_vmt(text_or_path)
    toks = list(_tokenize(text))
    # first token is the shader name followed by '{'
    if len(toks) >= 2 and isinstance(toks[0], tuple) and toks[1] == "{":
        shader = toks[0][1]
        params, _ = _parse_block(toks, 2)
        return {"shader": shader, "params": params}
    return {"shader": "", "params": _parse_block(toks, 0)[0]}


def read_vmt(path: str) -> dict:
    with open(path, "rb") as f:
        raw = f.read()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return parse_vmt(raw.decode(enc) + "\n")
        except UnicodeDecodeError:
            continue
    return parse_vmt(raw.decode("latin-1") + "\n")


def _flag(params: dict, key: str) -> bool:
    v = params.get(key)
    return isinstance(v, str) and v.strip() not in ("", "0", "false")


def material_flags(vmt: dict) -> dict:
    p = vmt["params"]
    return {
        "translucent": _flag(p, "$translucent"),
        "alphatest": _flag(p, "$alphatest"),
        "nocull": _flag(p, "$nocull"),
        "additive": _flag(p, "$additive"),
        "selfillum": _flag(p, "$selfillum"),
        "phong": _flag(p, "$phong"),
    }


def _find_file(materials_root: str, name: str, ext: str) -> Optional[str]:
    rel = name.replace("\\", "/").strip("/")
    p = os.path.join(materials_root, rel + ext)
    if os.path.isfile(p):
        return p
    # case-insensitive fallback (Linux-authored addons)
    d, base = os.path.split(p)
    if os.path.isdir(d):
        low = (base).lower()
        for f in os.listdir(d):
            if f.lower() == low:
                return os.path.join(d, f)
    return None


def resolve_textures(vmt_path: str, materials_root: str, out_dir: Optional[str] = None) -> Dict[str, str]:
    """Convert every texture referenced by *vmt_path* to PNG in *out_dir*; return role -> png path.

    Texture names in a VMT are relative to *materials_root* (the ``materials`` folder).  Missing
    textures are skipped.  If *out_dir* is None the PNGs are written next to the VTFs.
    Also exposes alpha-usage hints under the pseudo roles ``"_flags"`` is NOT included (str values only);
    use material_flags(read_vmt(path)) for the flags.
    """
    vmt = read_vmt(vmt_path)
    result: Dict[str, str] = {}
    done: Dict[str, str] = {}
    for key, role in TEXTURE_ROLES.items():
        val = vmt["params"].get(key)
        if not isinstance(val, str) or not val.strip() or role in result:
            continue
        vtf_path = _find_file(materials_root, val.strip(), ".vtf")
        if not vtf_path:
            continue
        if vtf_path in done:
            result[role] = done[vtf_path]
            continue
        target_dir = out_dir or os.path.dirname(vtf_path)
        os.makedirs(target_dir, exist_ok=True)
        png = os.path.join(target_dir, os.path.splitext(os.path.basename(vtf_path))[0] + ".png")
        if not os.path.isfile(png) or os.path.getmtime(png) < os.path.getmtime(vtf_path):
            vtf.vtf_to_png(vtf_path, png, keep_alpha=True if role == "color" and
                           (_flag(vmt["params"], "$translucent") or _flag(vmt["params"], "$alphatest")) else "auto")
        done[vtf_path] = png
        result[role] = png
    return result
