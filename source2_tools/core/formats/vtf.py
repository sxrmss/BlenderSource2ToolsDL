"""Valve Texture Format (VTF 7.0-7.5) decoder -> RGBA8, plus a minimal pure-python PNG writer.

Only the largest mip of the first frame / first face is decoded.  Pure python; if numpy is
importable a vectorised fast path is used for the block-compressed formats.

Public API:
    read_vtf(path_or_bytes, use_numpy=True) -> VtfImage   (.width .height .format_name .flags .rgba)
    write_png(path, width, height, rgba, alpha=True)
    vtf_to_png(src, dst, keep_alpha="auto") -> (width, height, format_name)
"""
from __future__ import annotations

import struct
import zlib
from typing import Optional

try:  # optional acceleration
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None

__all__ = ["VtfImage", "VtfError", "read_vtf", "write_png", "vtf_to_png", "FORMAT_NAMES"]


class VtfError(Exception):
    pass


FORMAT_NAMES = {
    -1: "NONE", 0: "RGBA8888", 1: "ABGR8888", 2: "RGB888", 3: "BGR888", 4: "RGB565", 5: "I8", 6: "IA88",
    7: "P8", 8: "A8", 9: "RGB888_BLUESCREEN", 10: "BGR888_BLUESCREEN", 11: "ARGB8888", 12: "BGRA8888",
    13: "DXT1", 14: "DXT3", 15: "DXT5", 16: "BGRX8888", 17: "BGR565", 18: "BGRX5551", 19: "BGRA4444",
    20: "DXT1_ONEBITALPHA", 21: "BGRA5551", 22: "UV88", 23: "UVWQ8888", 24: "RGBA16161616F",
    25: "RGBA16161616", 26: "UVLX8888",
}

# bytes per pixel for the uncompressed formats we support
_BPP = {0: 4, 1: 4, 2: 3, 3: 3, 4: 2, 5: 1, 6: 2, 8: 1, 11: 4, 12: 4, 16: 4, 17: 2, 18: 2, 19: 2, 21: 2, 22: 2,
        23: 4, 26: 4, 24: 8, 25: 8}
_DXT_BLOCK = {13: 8, 20: 8, 14: 16, 15: 16}


class VtfImage:
    def __init__(self, width, height, fmt, flags, version, rgba, frames=1, mips=1):
        self.width = width
        self.height = height
        self.format = fmt
        self.format_name = FORMAT_NAMES.get(fmt, str(fmt))
        self.flags = flags
        self.version = version
        self.rgba = rgba  # bytes, width*height*4, top row first
        self.frames = frames
        self.mips = mips

    def has_alpha(self) -> bool:
        return any(a != 255 for a in self.rgba[3::4])


def _image_size(fmt: int, w: int, h: int) -> int:
    if fmt in _DXT_BLOCK:
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * _DXT_BLOCK[fmt]
    if fmt in _BPP:
        return w * h * _BPP[fmt]
    if fmt == 7:
        return w * h
    raise VtfError("unsupported VTF image format %s" % FORMAT_NAMES.get(fmt, fmt))


# --------------------------------------------------------------------------- header
def _parse(data: bytes):
    if data[:4] != b"VTF\0":
        raise VtfError("not a VTF file")
    vmaj, vmin = struct.unpack_from("<II", data, 4)
    if vmaj != 7 or vmin > 5:
        raise VtfError("unsupported VTF version %d.%d" % (vmaj, vmin))
    (hdrsize, w, h, flags, frames, first) = struct.unpack_from("<IHHIHH", data, 12)
    fmt = struct.unpack_from("<i", data, 52)[0]
    mips = data[56]
    low_fmt = struct.unpack_from("<i", data, 57)[0]
    lw, lh = data[61], data[62]
    depth = struct.unpack_from("<H", data, 63)[0] if vmin >= 2 else 1
    return vmin, hdrsize, w, h, flags, frames, fmt, mips, low_fmt, lw, lh, max(depth, 1)


def _data_offset(data: bytes, vmin, hdrsize, w, h, flags, frames, fmt, mips, low_fmt, lw, lh, depth) -> int:
    """Byte offset of mip 0 / frame 0 / face 0."""
    pos = None
    if vmin >= 3:
        nres = struct.unpack_from("<I", data, 68)[0]
        for i in range(nres):
            tag = data[80 + i * 8:80 + i * 8 + 3]
            (roff,) = struct.unpack_from("<I", data, 80 + i * 8 + 4)
            if tag == b"0\x00\x00":
                pos = roff  # start of the whole mip chain (smallest mip first)
    if pos is None:
        pos = hdrsize
        if low_fmt != -1 and lw and lh:
            pos += _image_size(low_fmt, lw, lh)
    faces = 1
    if flags & 0x4000:  # ENVMAP
        faces = 7 if (vmin < 5 and first_frame_special(data)) else 6
    # mips are stored smallest -> largest
    for m in range(mips - 1, 0, -1):
        mw, mh = max(1, w >> m), max(1, h >> m)
        pos += _image_size(fmt, mw, mh) * frames * faces * depth
    return pos


def first_frame_special(data: bytes) -> bool:
    return struct.unpack_from("<H", data, 26)[0] != 0xFFFF


# --------------------------------------------------------------------------- DXT (pure python)
def _c565(c: int):
    r = (c >> 11) & 31
    g = (c >> 5) & 63
    b = c & 31
    return ((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2))


_C565 = [_c565(c) for c in range(65536)]
_IDX2 = [bytes((b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3)) for b in range(256)]
_IDX3_ROW = [bytes((v & 7, (v >> 3) & 7, (v >> 6) & 7, (v >> 9) & 7)) for v in range(4096)]
_PAL_CACHE = {}
_APAL_CACHE = {}


def _palette(c0: int, c1: int, four: bool, onebit: bool):
    key = (c0, c1, four, onebit)
    p = _PAL_CACHE.get(key)
    if p is not None:
        return p
    r0, g0, b0 = _C565[c0]
    r1, g1, b1 = _C565[c1]
    if c0 > c1 or four:
        p2 = bytes(((2 * r0 + r1) // 3, (2 * g0 + g1) // 3, (2 * b0 + b1) // 3))
        p3 = bytes(((r0 + 2 * r1) // 3, (g0 + 2 * g1) // 3, (b0 + 2 * b1) // 3))
        trans = False
    else:
        p2 = bytes(((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2))
        p3 = b"\0\0\0"
        trans = onebit
    pal = [bytes((r0, g0, b0)), bytes((r1, g1, b1)), p2, p3]
    res = (pal, trans)
    if len(_PAL_CACHE) > 200000:
        _PAL_CACHE.clear()
    _PAL_CACHE[key] = res
    return res


def _alpha_table(a0: int, a1: int) -> bytes:
    key = (a0, a1)
    t = _APAL_CACHE.get(key)
    if t is not None:
        return t
    if a0 > a1:
        ap = [a0, a1] + [((7 - i) * a0 + i * a1) // 7 for i in range(1, 7)]
    else:
        ap = [a0, a1] + [((5 - i) * a0 + i * a1) // 5 for i in range(1, 5)] + [0, 255]
    t = bytes(ap) + bytes(248)
    if len(_APAL_CACHE) > 20000:
        _APAL_CACHE.clear()
    _APAL_CACHE[key] = t
    return t


def _decode_dxt_py(data: bytes, off: int, w: int, h: int, fmt: int) -> bytes:
    bw, bh = (w + 3) // 4, (h + 3) // 4
    bs = _DXT_BLOCK[fmt]
    pw = bw * 4
    rgb = [bytearray(pw * 3) for _ in range(bh * 4)]
    alpha = [bytearray(b"\xff" * pw) for _ in range(bh * 4)] if fmt != 13 else None
    onebit = fmt == 20
    four = fmt in (14, 15)
    if onebit:
        alpha = [bytearray(b"\xff" * pw) for _ in range(bh * 4)]
    unpack_c = struct.Struct("<HHI").unpack_from
    pos = off
    join = b"".join
    for by in range(bh):
        r0, r1, r2, r3 = rgb[by * 4:by * 4 + 4]
        rows = (r0, r1, r2, r3)
        if alpha is not None:
            arows = alpha[by * 4:by * 4 + 4]
        for bx in range(bw):
            cpos = pos + (bs - 8)
            c0, c1, bits = unpack_c(data, cpos)
            pal, trans = _palette(c0, c1, four, onebit)
            x12 = bx * 12
            for r in range(4):
                idx = _IDX2[(bits >> (8 * r)) & 255]
                rows[r][x12:x12 + 12] = join([pal[i] for i in idx])
                if trans:
                    for k in range(4):
                        if idx[k] == 3:
                            arows[r][bx * 4 + k] = 0
            if fmt == 14:
                (a64,) = struct.unpack_from("<Q", data, pos)
                x4 = bx * 4
                for r in range(4):
                    v = (a64 >> (16 * r)) & 0xFFFF
                    arows[r][x4:x4 + 4] = bytes(((v & 15) * 17, ((v >> 4) & 15) * 17,
                                                 ((v >> 8) & 15) * 17, ((v >> 12) & 15) * 17))
            elif fmt == 15:
                a0, a1 = data[pos], data[pos + 1]
                tbl = _alpha_table(a0, a1)
                abits = int.from_bytes(data[pos + 2:pos + 8], "little")
                x4 = bx * 4
                for r in range(4):
                    arows[r][x4:x4 + 4] = _IDX3_ROW[(abits >> (12 * r)) & 4095].translate(tbl)
            pos += bs
    return _interleave(rgb, alpha, pw, w, h)


def _interleave(rgb_rows, alpha_rows, pw: int, w: int, h: int) -> bytes:
    rgb = b"".join(bytes(r) for r in rgb_rows[:h]) if pw == w else \
        b"".join(bytes(r[:w * 3]) for r in rgb_rows[:h])
    if alpha_rows is None:
        a = b"\xff" * (w * h)
    elif pw == w:
        a = b"".join(bytes(r) for r in alpha_rows[:h])
    else:
        a = b"".join(bytes(r[:w]) for r in alpha_rows[:h])
    out = bytearray(w * h * 4)
    out[0::4] = rgb[0::3]
    out[1::4] = rgb[1::3]
    out[2::4] = rgb[2::3]
    out[3::4] = a
    return bytes(out)


# --------------------------------------------------------------------------- DXT (numpy)
def _decode_dxt_np(data: bytes, off: int, w: int, h: int, fmt: int) -> bytes:
    np = _np
    bw, bh = (w + 3) // 4, (h + 3) // 4
    bs = _DXT_BLOCK[fmt]
    blk = np.frombuffer(data, dtype=np.uint8, count=bw * bh * bs, offset=off).reshape(bh, bw, bs)
    cb = np.ascontiguousarray(blk[:, :, bs - 8:])
    c0 = cb[:, :, 0].astype(np.uint16) | (cb[:, :, 1].astype(np.uint16) << 8)
    c1 = cb[:, :, 2].astype(np.uint16) | (cb[:, :, 3].astype(np.uint16) << 8)
    bits = (cb[:, :, 4].astype(np.uint32) | (cb[:, :, 5].astype(np.uint32) << 8) |
            (cb[:, :, 6].astype(np.uint32) << 16) | (cb[:, :, 7].astype(np.uint32) << 24))

    def expand(c):
        r = ((c >> 11) & 31).astype(np.int32)
        g = ((c >> 5) & 63).astype(np.int32)
        b = (c & 31).astype(np.int32)
        return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], axis=-1)

    e0, e1 = expand(c0), expand(c1)
    four = (c0 > c1) | (fmt in (14, 15))
    p2 = np.where(four[..., None], (2 * e0 + e1) // 3, (e0 + e1) // 2)
    p3 = np.where(four[..., None], (e0 + 2 * e1) // 3, 0)
    pal = np.stack([e0, e1, p2, p3], axis=2)  # bh,bw,4,3
    sh = (np.arange(16, dtype=np.uint32) * 2)[None, None, :]
    idx = ((bits[:, :, None] >> sh) & 3).astype(np.intp)  # bh,bw,16
    pix = np.take_along_axis(pal, idx[..., None].repeat(3, axis=3), axis=2)  # bh,bw,16,3
    out = np.empty((bh, bw, 16, 4), dtype=np.uint8)
    out[..., :3] = pix
    out[..., 3] = 255
    if fmt == 20:
        out[..., 3] = np.where((~four)[..., None] & (idx == 3), 0, 255)
    elif fmt == 14:
        a = blk[:, :, :8].reshape(bh, bw, 8)
        lo = (a & 15).astype(np.uint8) * 17
        hi = (a >> 4).astype(np.uint8) * 17
        out[..., 3] = np.stack([lo, hi], axis=-1).reshape(bh, bw, 16)
    elif fmt == 15:
        a0 = blk[:, :, 0].astype(np.int32)
        a1 = blk[:, :, 1].astype(np.int32)
        ab = np.zeros((bh, bw), dtype=np.uint64)
        for k in range(6):
            ab |= blk[:, :, 2 + k].astype(np.uint64) << np.uint64(8 * k)
        sh3 = (np.arange(16, dtype=np.uint64) * np.uint64(3))[None, None, :]
        ai = ((ab[:, :, None] >> sh3) & np.uint64(7)).astype(np.intp)
        ap = np.zeros((bh, bw, 8), dtype=np.int32)
        ap[..., 0], ap[..., 1] = a0, a1
        gt = a0 > a1
        for i in range(1, 7):
            ap[..., i + 1] = np.where(gt, ((7 - i) * a0 + i * a1) // 7,
                                      ((5 - i) * a0 + i * a1) // 5 if i <= 4 else (0 if i == 5 else 255))
        # 6-alpha mode: entries 6,7 = 0,255
        ap[..., 6] = np.where(gt, ap[..., 6], 0)
        ap[..., 7] = np.where(gt, ap[..., 7], 255)
        out[..., 3] = np.take_along_axis(ap, ai, axis=2).astype(np.uint8)
    img = out.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return np.ascontiguousarray(img[:h, :w]).tobytes()


# --------------------------------------------------------------------------- uncompressed
def _decode_raw(data: bytes, off: int, w: int, h: int, fmt: int) -> bytes:
    n = w * h
    src = data[off:off + n * _BPP.get(fmt, 1)]
    if len(src) < n * _BPP.get(fmt, 1):
        raise VtfError("truncated VTF data")
    out = bytearray(n * 4)
    if fmt == 0:      # RGBA8888
        return bytes(src)
    if fmt == 12:     # BGRA8888
        out[0::4], out[1::4], out[2::4], out[3::4] = src[2::4], src[1::4], src[0::4], src[3::4]
    elif fmt == 16:   # BGRX8888
        out[0::4], out[1::4], out[2::4] = src[2::4], src[1::4], src[0::4]
        out[3::4] = b"\xff" * n
    elif fmt == 1:    # ABGR8888
        out[0::4], out[1::4], out[2::4], out[3::4] = src[3::4], src[2::4], src[1::4], src[0::4]
    elif fmt == 11:   # ARGB8888
        out[0::4], out[1::4], out[2::4], out[3::4] = src[1::4], src[2::4], src[3::4], src[0::4]
    elif fmt in (2, 9):   # RGB888
        out[0::4], out[1::4], out[2::4] = src[0::3], src[1::3], src[2::3]
        out[3::4] = b"\xff" * n
    elif fmt in (3, 10):  # BGR888
        out[0::4], out[1::4], out[2::4] = src[2::3], src[1::3], src[0::3]
        out[3::4] = b"\xff" * n
    elif fmt == 5:    # I8
        out[0::4] = out[1::4] = out[2::4] = src
        out[3::4] = b"\xff" * n
    elif fmt == 6:    # IA88
        out[0::4] = out[1::4] = out[2::4] = src[0::2]
        out[3::4] = src[1::2]
    elif fmt == 8:    # A8
        out[0::4] = out[1::4] = out[2::4] = b"\xff" * n
        out[3::4] = src
    elif fmt == 22:   # UV88 -> R,G
        out[0::4], out[1::4] = src[0::2], src[1::2]
        out[3::4] = b"\xff" * n
    elif fmt in (23, 26):  # UVWQ8888 / UVLX8888
        out[0::4], out[1::4], out[2::4], out[3::4] = src[0::4], src[1::4], src[2::4], b"\xff" * n
    elif fmt in (4, 17, 18, 19, 21):
        v = struct.unpack("<%dH" % n, src)
        for i, c in enumerate(v):
            if fmt == 4:    # RGB565
                r, g, b, a = (c >> 11) & 31, (c >> 5) & 63, c & 31, 255
                r, g, b = (r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)
            elif fmt == 17:  # BGR565
                b, g, r, a = (c >> 11) & 31, (c >> 5) & 63, c & 31, 255
                r, g, b = (r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)
            elif fmt == 19:  # BGRA4444 (stored as ARGB nibbles: a r g b)
                a, r, g, b = ((c >> 12) & 15) * 17, ((c >> 8) & 15) * 17, ((c >> 4) & 15) * 17, (c & 15) * 17
            else:           # BGRX5551 / BGRA5551
                a = 255 if fmt == 18 else (255 if c & 0x8000 else 0)
                r, g, b = (c >> 10) & 31, (c >> 5) & 31, c & 31
                r, g, b = (r << 3) | (r >> 2), (g << 3) | (g >> 2), (b << 3) | (b >> 2)
            out[i * 4:i * 4 + 4] = bytes((r, g, b, a))
    elif fmt in (24, 25):
        # 16-bit per channel: take high byte (float16 treated by clamping)
        if fmt == 25:
            hi = src[1::2]
        else:
            vals = struct.unpack("<%de" % (n * 4), src)
            hi = bytes(max(0, min(255, int(round(v * 255)))) for v in vals)
        out[0::4], out[1::4], out[2::4], out[3::4] = hi[0::4], hi[1::4], hi[2::4], hi[3::4]
    else:
        raise VtfError("unsupported VTF image format %s" % FORMAT_NAMES.get(fmt, fmt))
    return bytes(out)


# --------------------------------------------------------------------------- public
def read_vtf(src, use_numpy: bool = True) -> VtfImage:
    data = src if isinstance(src, (bytes, bytearray)) else open(src, "rb").read()
    data = bytes(data)
    (vmin, hdrsize, w, h, flags, frames, fmt, mips, low_fmt, lw, lh, depth) = _parse(data)
    off = _data_offset(data, vmin, hdrsize, w, h, flags, frames, fmt, mips, low_fmt, lw, lh, depth)
    need = _image_size(fmt, w, h) if fmt != 7 else w * h
    if off + need > len(data):
        raise VtfError("truncated VTF (need %d bytes at %d, file is %d)" % (need, off, len(data)))
    if fmt in _DXT_BLOCK:
        if use_numpy and _np is not None:
            rgba = _decode_dxt_np(data, off, w, h, fmt)
        else:
            rgba = _decode_dxt_py(data, off, w, h, fmt)
    else:
        rgba = _decode_raw(data, off, w, h, fmt)
    return VtfImage(w, h, fmt, flags, "7.%d" % vmin, rgba, frames, mips)


def write_png(path: str, width: int, height: int, rgba: bytes, alpha: bool = True) -> None:
    """Write 8-bit RGBA (alpha=True) or RGB (alpha=False, alpha channel dropped) PNG."""
    if alpha:
        raw_rows = rgba
        stride, ctype = width * 4, 6
    else:
        rgb = bytearray(width * height * 3)
        rgb[0::3], rgb[1::3], rgb[2::3] = rgba[0::4], rgba[1::4], rgba[2::4]
        raw_rows, stride, ctype = bytes(rgb), width * 3, 2
    raw = b"".join([b"\0" + raw_rows[y * stride:(y + 1) * stride] for y in range(height)])

    def chunk(tag: bytes, body: bytes) -> bytes:
        c = struct.pack(">I", len(body)) + tag + body
        return c + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, ctype, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def vtf_to_png(src: str, dst: str, keep_alpha="auto"):
    """Convert a VTF file to PNG.  keep_alpha: True / False / "auto" (keep only if not fully opaque)."""
    img = read_vtf(src)
    if keep_alpha == "auto":
        a = img.rgba[3::4]
        keep = a.count(255) != len(a)
    else:
        keep = bool(keep_alpha)
    write_png(dst, img.width, img.height, img.rgba, alpha=keep)
    return img.width, img.height, img.format_name
