"""Pure-Python helpers for the Textures & UVs tools (no Maya needed, unit-tested with plain pytest).

* image headers  -> size / alpha channel without decoding pixels (png, tga, jpg, bmp, psd, dds)
* texture rules  -> power-of-two / size / format warnings
* UV maths       -> signed area, flipped / zero-area / out-of-range classification, approximate overlap
* the checker PNG used by the viewport "checker preview"
* the table of per-shader ``s2_*`` settings (type, default, range) shared by the tab and materials_export
"""
from __future__ import annotations

import os
import struct
import zlib
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

__all__ = ["S2_SETTINGS", "image_info", "is_pow2", "texture_issues", "polygon_area", "uv_face_flags",
           "overlapping_faces", "write_checker_png", "SUPPORTED_EXT", "CONVERT_EXT", "level_rank"]

#: formats the Source 2 resource compiler reads directly
SUPPORTED_EXT = (".png", ".tga", ".jpg", ".jpeg", ".psd", ".tif", ".tiff")
#: formats Maya can read and write out as PNG for us
CONVERT_EXT = (".bmp", ".exr", ".hdr", ".iff", ".tx", ".gif", ".dds", ".sgi", ".rgb", ".pic")

#: per-shader overrides read by ``materials_export.material_from_shader``:
#: attr -> (kind, default, min, max).  ``None`` default = "automatic" (attribute absent).
S2_SETTINGS = {
    "s2_alpha_test": ("bool", None, None, None),      # absent = automatic (texture alpha), 0/1 = forced
    "s2_double_sided": ("bool", False, None, None),
    "s2_roughness": ("float", 0.75, 0.0, 1.0),
    "s2_metalness": ("float", 0.0, 0.0, 1.0),
    "s2_outline_tint": ("color", (0.05, 0.03, 0.05), 0.0, 1.0),
    "s2_outline_strength": ("float", 0.85, 0.0, 1.0),
    "s2_rim_light": ("float", 0.15, 0.0, 1.0),
    "s2_self_illum": ("path", "", None, None),        # emissive mask image
}


def level_rank(level: str) -> int:
    return {"error": 0, "warn": 1, "info": 2, "ok": 3}.get(level, 3)


# --------------------------------------------------------------------------- image headers
def image_info(path: str) -> Dict[str, object]:
    """``{format, width, height, alpha}`` read from the file header.  Unknown parts are ``None``.

    ``alpha`` says whether the file has an alpha *channel* (not whether it is used).
    """
    out = {"format": os.path.splitext(path)[1].lower().lstrip("."), "width": None, "height": None, "alpha": None}
    try:
        with open(path, "rb") as f:
            head = f.read(65536)
    except (IOError, OSError):
        return out
    try:
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", head[16:24])
            ctype = head[25]
            out.update(format="png", width=w, height=h,
                       alpha=ctype in (4, 6) or (ctype == 3 and b"tRNS" in head[:4096]))
        elif head[:2] == b"\xff\xd8":
            i = 2
            while i + 9 < len(head):
                if head[i] != 0xFF:
                    i += 1
                    continue
                m = head[i + 1]
                if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
                    i += 2
                    continue
                ln = struct.unpack(">H", head[i + 2:i + 4])[0]
                if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
                    h, w = struct.unpack(">HH", head[i + 5:i + 9])
                    out.update(format="jpg", width=w, height=h, alpha=False)
                    break
                i += 2 + ln
        elif head[:4] == b"8BPS":
            ch = struct.unpack(">H", head[12:14])[0]
            h, w = struct.unpack(">II", head[14:22])
            out.update(format="psd", width=w, height=h, alpha=ch >= 4)
        elif head[:2] == b"BM":
            w, h = struct.unpack("<ii", head[18:26])
            bpp = struct.unpack("<H", head[28:30])[0]
            out.update(format="bmp", width=w, height=abs(h), alpha=bpp == 32)
        elif head[:4] == b"DDS ":
            h, w = struct.unpack("<II", head[12:20])
            out.update(format="dds", width=w, height=h, alpha=None)
        elif os.path.splitext(path)[1].lower() == ".tga" and len(head) >= 18:
            w, h = struct.unpack("<HH", head[12:16])
            bpp = head[16]
            out.update(format="tga", width=w, height=h, alpha=bpp == 32)
    except (struct.error, IndexError):
        pass
    return out


def is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def texture_issues(path: str, info: Optional[dict] = None, role: str = "color") -> List[Tuple[str, str]]:
    """``[(level, message)]`` for one texture file.  ``info`` overrides the header read (e.g. from Maya)."""
    label = "%s texture" % role
    if not path:
        return [("warn", "no %s texture set" % role)]
    if not os.path.isfile(path):
        return [("error", "%s is missing on disk: %s" % (label, path))]
    ext = os.path.splitext(path)[1].lower()
    out = []
    if ext not in SUPPORTED_EXT:
        if ext in CONVERT_EXT:
            out.append(("warn", "%s format %s is not read by the compiler; it is converted to PNG at build "
                                "(or use 'Convert to PNG')" % (label, ext)))
        else:
            out.append(("error", "%s format %s is not supported: save it as PNG or TGA" % (label, ext or "(none)")))
    elif ext in (".psd", ".tif", ".tiff"):
        out.append(("info", "%s is a %s: layers are flattened by the compiler; PNG/TGA is safer" % (label, ext)))
    info = info or image_info(path)
    w, h = info.get("width"), info.get("height")
    if w and h:
        if not (is_pow2(w) and is_pow2(h)):
            out.append(("warn", "%s is %dx%d: not power-of-two (mip maps / compression work best with 1024, 2048, ...)"
                        % (label, w, h)))
        if max(w, h) > 4096:
            out.append(("warn", "%s is %dx%d: larger than 4096, it will be huge in memory" % (label, w, h)))
    return out


# --------------------------------------------------------------------------- UV maths
def polygon_area(poly: Sequence[Tuple[float, float]]) -> float:
    """Signed area (shoelace); positive = counter-clockwise in UV space."""
    a = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return a * 0.5


def uv_face_flags(poly: Sequence[Tuple[float, float]], eps: float = 1e-9, margin: float = 1e-4) -> Set[str]:
    """Subset of ``{"zero", "flipped", "outside"}`` for one face polygon in UV space."""
    flags = set()
    a = polygon_area(poly)
    if abs(a) <= eps:
        flags.add("zero")
    elif a < 0:
        flags.add("flipped")
    for u, v in poly:
        if u < -margin or u > 1.0 + margin or v < -margin or v > 1.0 + margin:
            flags.add("outside")
            break
    return flags


def _fan(poly):
    for i in range(1, len(poly) - 1):
        yield poly[0], poly[i], poly[i + 1]


def overlapping_faces(faces: Iterable[Tuple[object, object, Sequence[Tuple[float, float]]]], res: int = 128):
    """Approximate overlap between *different shells*.

    ``faces`` = ``(key, shell_id, polygon)``.  Each triangle is rasterised on a ``res x res`` grid per 0..1
    tile (cell centres inside the triangle); a cell claimed by two shells flags the faces involved.
    Returns the set of face keys.  Small faces covering no cell centre are ignored (approximation).
    """
    owner: Dict[Tuple[int, int], Tuple[object, object]] = {}
    flagged: Set[object] = set()
    inv = float(res)
    for key, shell, poly in faces:
        for a, b, c in _fan(poly):
            minx = min(a[0], b[0], c[0])
            maxx = max(a[0], b[0], c[0])
            miny = min(a[1], b[1], c[1])
            maxy = max(a[1], b[1], c[1])
            ix0, ix1 = int(minx * inv), int(maxx * inv)
            iy0, iy1 = int(miny * inv), int(maxy * inv)
            if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 4 * res * res:
                continue
            d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(d) < 1e-14:
                continue
            for ix in range(ix0, ix1 + 1):
                px = (ix + 0.5) / inv
                for iy in range(iy0, iy1 + 1):
                    py = (iy + 0.5) / inv
                    l1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / d
                    l2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / d
                    if l1 < 0 or l2 < 0 or l1 + l2 > 1:
                        continue
                    cell = (ix, iy)
                    o = owner.get(cell)
                    if o is None:
                        owner[cell] = (shell, key)
                    elif o[0] != shell:
                        flagged.add(key)
                        flagged.add(o[1])
    return flagged


# --------------------------------------------------------------------------- checker image
def write_checker_png(path: str, size: int = 512, cells: int = 16) -> str:
    """Write a UV checker: grey/white cells tinted red along U and green along V (stretch is easy to read)."""
    size = max(cells, int(size))
    rows = []
    cell = size // cells
    for y in range(size):
        row = bytearray(b"\x00")
        cy = y // cell
        for x in range(size):
            cx = x // cell
            on = (cx + cy) & 1
            base = 235 if on else 70
            r = base
            g = base
            b = base
            t = cx / float(cells)
            s = cy / float(cells)
            r = int(base * (0.55 + 0.45 * t) + (30 if on else 0) * t)
            g = int(base * (0.55 + 0.45 * s))
            b = int(base * 0.75 + (40 if on else 0))
            # darker grid lines every cell edge
            if x % cell == 0 or y % cell == 0:
                r, g, b = r // 2, g // 2, b // 2
            row += bytes((min(r, 255), min(g, 255), min(b, 255)))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    return path
