"""VPK (Valve package) reader + single-file v2 writer. Pure python, no Maya imports.

Writer output matches what Deadlock mod tools produce: ``<name>_dir.vpk`` (version 2) with every
file embedded in the dir file (archive index 0x7FFF), CRC32 per file, an empty archive-MD5 section
and the 48-byte "other MD5" section (tree MD5, archive-MD5-section MD5, whole-file MD5), no signature.
Verified with ``Source2Viewer-CLI --vpk_verify``.

Reader supports v1 and v2 and multi-archive packs (``pak01_dir.vpk`` + ``pak01_000.vpk`` ...).

    r = VpkReader(path)
    r.list("models/heroes_wip/necro/")     -> [paths]
    r.read("models/.../necro.vmdl_c")      -> bytes
    r.extract("path", out_dir)             -> written file path
    write_vpk(out_path, {"models/x.vmdl_c": "C:/disk/file" | b"bytes"})
"""
from __future__ import annotations

import hashlib
import os
import struct
import zlib
from typing import Dict, Iterable, List, Mapping, Optional, Tuple, Union

VPK_SIGNATURE = 0x55AA1234
EMBEDDED_ARCHIVE_INDEX = 0x7FFF
_TERMINATOR = 0xFFFF
Source = Union[str, bytes, bytearray]


class VpkError(Exception):
    pass


class VpkEntry(object):
    __slots__ = ("path", "crc", "preload", "archive_index", "offset", "length")

    def __init__(self, path, crc, preload, archive_index, offset, length):
        self.path = path
        self.crc = crc
        self.preload = preload          # bytes stored inside the tree
        self.archive_index = archive_index
        self.offset = offset            # relative to data section (embedded) or archive start
        self.length = length            # bytes in archive (excluding preload)

    @property
    def size(self) -> int:
        return len(self.preload) + self.length

    def __repr__(self):
        return "VpkEntry(%r, size=%d, archive=%d)" % (self.path, self.size, self.archive_index)


def _read_cstr(buf: bytes, pos: int) -> Tuple[str, int]:
    end = buf.index(b"\x00", pos)
    return buf[pos:end].decode("utf-8", "replace"), end + 1


class VpkReader(object):
    def __init__(self, dir_path: str):
        self.dir_path = os.path.abspath(dir_path)
        self.entries: Dict[str, VpkEntry] = {}
        self.version = 0
        self._tree_size = 0
        self._data_offset = 0      # absolute offset of the embedded data section
        self._file_data_size = 0
        self._archive_md5_size = 0
        self._other_md5_size = 0
        self._sig_size = 0
        self._parse()

    # -- parsing
    def _parse(self) -> None:
        with open(self.dir_path, "rb") as f:
            head = f.read(28)
            sig, ver = struct.unpack_from("<II", head, 0)
            if sig != VPK_SIGNATURE:
                raise VpkError("not a VPK file: %s" % self.dir_path)
            self.version = ver
            if ver == 1:
                (self._tree_size,) = struct.unpack_from("<I", head, 8)
                header_size = 12
            elif ver == 2:
                (self._tree_size, self._file_data_size, self._archive_md5_size,
                 self._other_md5_size, self._sig_size) = struct.unpack_from("<5I", head, 8)
                header_size = 28
            else:
                raise VpkError("unsupported VPK version %d" % ver)
            self._header_size = header_size
            f.seek(header_size)
            tree = f.read(self._tree_size)
        self._data_offset = header_size + self._tree_size
        self._tree = tree
        self._parse_tree(tree)

    def _parse_tree(self, tree: bytes) -> None:
        pos = 0
        entries = self.entries
        while True:
            ext, pos = _read_cstr(tree, pos)
            if ext == "":
                break
            while True:
                path, pos = _read_cstr(tree, pos)
                if path == "":
                    break
                while True:
                    name, pos = _read_cstr(tree, pos)
                    if name == "":
                        break
                    crc, pre_len, arch, off, length, term = struct.unpack_from("<IHHIIH", tree, pos)
                    pos += 18
                    if term != _TERMINATOR:
                        raise VpkError("bad entry terminator")
                    preload = tree[pos:pos + pre_len]
                    pos += pre_len
                    p = "" if path == " " else path
                    e = "" if ext == " " else ext
                    full = (p + "/" if p else "") + ("" if name == " " else name) + ("." + e if e else "")
                    entries[full] = VpkEntry(full, crc, bytes(preload), arch, off, length)

    # -- queries
    def list(self, prefix: Optional[str] = None) -> List[str]:
        keys = sorted(self.entries)
        if prefix:
            pl = prefix.lower().replace("\\", "/")
            keys = [k for k in keys if k.lower().startswith(pl)]
        return keys

    def __contains__(self, path: str) -> bool:
        return path.replace("\\", "/") in self.entries

    def __len__(self) -> int:
        return len(self.entries)

    def archive_path(self, index: int) -> str:
        base = self.dir_path
        if base.endswith("_dir.vpk"):
            return "%s_%03d.vpk" % (base[:-8], index)
        raise VpkError("cannot locate archive %d for %s" % (index, base))

    def read(self, path: str, verify: bool = False) -> bytes:
        e = self.entries.get(path.replace("\\", "/"))
        if e is None:
            raise KeyError(path)
        if e.length:
            if e.archive_index == EMBEDDED_ARCHIVE_INDEX:
                fname, off = self.dir_path, self._data_offset + e.offset
            else:
                fname, off = self.archive_path(e.archive_index), e.offset
            with open(fname, "rb") as f:
                f.seek(off)
                data = e.preload + f.read(e.length)
        else:
            data = e.preload
        if verify and (zlib.crc32(data) & 0xFFFFFFFF) != e.crc:
            raise VpkError("CRC mismatch for %s" % path)
        return data

    def extract(self, path: str, out_dir: str, verify: bool = True) -> str:
        data = self.read(path, verify=verify)
        dest = os.path.join(out_dir, *path.split("/"))
        d = os.path.dirname(dest)
        if d and not os.path.isdir(d):
            os.makedirs(d)
        with open(dest, "wb") as f:
            f.write(data)
        return dest

    def verify(self) -> List[str]:
        """Return a list of problems (empty == OK): entry CRCs and, for v2, the MD5 sections."""
        problems: List[str] = []
        for p in self.entries:
            try:
                self.read(p, verify=True)
            except Exception as ex:  # noqa: BLE001
                problems.append("%s: %s" % (p, ex))
        if self.version == 2 and self._other_md5_size >= 48:
            with open(self.dir_path, "rb") as f:
                md5_off = (self._header_size + self._tree_size + self._file_data_size
                           + self._archive_md5_size)
                f.seek(md5_off)
                tree_md5, arch_md5, whole_md5 = struct.unpack("<16s16s16s", f.read(48))
                if hashlib.md5(self._tree).digest() != tree_md5:
                    problems.append("tree MD5 mismatch")
                f.seek(self._header_size + self._tree_size + self._file_data_size)
                if hashlib.md5(f.read(self._archive_md5_size)).digest() != arch_md5:
                    problems.append("archive-MD5-section MD5 mismatch")
                f.seek(0)
                h = hashlib.md5()
                remaining = md5_off + 32
                while remaining > 0:
                    chunk = f.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    h.update(chunk)
                    remaining -= len(chunk)
                if h.digest() != whole_md5:
                    problems.append("whole-file MD5 mismatch")
        return problems


# --------------------------------------------------------------------------- writer
def _normalize(path: str) -> str:
    p = path.replace("\\", "/").strip("/").lower()
    if not p or "//" in p:
        raise VpkError("bad VPK path %r" % path)
    return p


def _split(path: str) -> Tuple[str, str, str]:
    d, _, fname = path.rpartition("/")
    name, dot, ext = fname.rpartition(".")
    if not dot:
        name, ext = fname, ""
    return ext or " ", d or " ", name or " "


def write_vpk(out_path: str, files: Union[Mapping[str, Source], Iterable[Tuple[str, Source]]]) -> Dict[str, VpkEntry]:
    """Write a single-file v2 ``*_dir.vpk``.

    ``files`` maps a game-relative path ("models/heroes_wip/necro/necro.vmdl_c") to either a
    filesystem path (str that exists) or raw bytes.  Paths are lowercased.  Returns the entries.
    """
    items = files.items() if hasattr(files, "items") else files
    blobs: Dict[str, bytes] = {}
    for vpath, src in items:
        key = _normalize(vpath)
        if isinstance(src, (bytes, bytearray)):
            data = bytes(src)
        else:
            with open(src, "rb") as f:
                data = f.read()
        blobs[key] = data

    tree: Dict[str, Dict[str, Dict[str, str]]] = {}
    for key in blobs:
        ext, d, name = _split(key)
        tree.setdefault(ext, {}).setdefault(d, {})[name] = key

    entries: Dict[str, VpkEntry] = {}
    tree_buf = bytearray()
    data_buf = bytearray()
    for ext in sorted(tree):
        tree_buf += ext.encode("utf-8") + b"\x00"
        for d in sorted(tree[ext]):
            tree_buf += d.encode("utf-8") + b"\x00"
            for name in sorted(tree[ext][d]):
                key = tree[ext][d][name]
                data = blobs[key]
                crc = zlib.crc32(data) & 0xFFFFFFFF
                off = len(data_buf)
                data_buf += data
                tree_buf += name.encode("utf-8") + b"\x00"
                tree_buf += struct.pack("<IHHIIH", crc, 0, EMBEDDED_ARCHIVE_INDEX, off, len(data), _TERMINATOR)
                entries[key] = VpkEntry(key, crc, b"", EMBEDDED_ARCHIVE_INDEX, off, len(data))
            tree_buf += b"\x00"
        tree_buf += b"\x00"
    tree_buf += b"\x00"

    header = struct.pack("<7I", VPK_SIGNATURE, 2, len(tree_buf), len(data_buf), 0, 48, 0)
    tree_md5 = hashlib.md5(bytes(tree_buf)).digest()
    arch_md5 = hashlib.md5(b"").digest()
    whole = hashlib.md5()
    whole.update(header)
    whole.update(bytes(tree_buf))
    whole.update(bytes(data_buf))
    whole.update(tree_md5)
    whole.update(arch_md5)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header)
        f.write(tree_buf)
        f.write(data_buf)
        f.write(tree_md5)
        f.write(arch_md5)
        f.write(whole.digest())
    if os.path.exists(out_path):
        os.remove(out_path)
    os.rename(tmp, out_path)
    return entries


def write_vpk_from_dir(out_path: str, root_dir: str, skip_ext: Tuple[str, ...] = ()) -> Dict[str, VpkEntry]:
    """Pack every file below ``root_dir`` (paths relative to it)."""
    files: Dict[str, str] = {}
    for dp, _dn, fns in os.walk(root_dir):
        for fn in fns:
            if skip_ext and fn.lower().endswith(tuple(skip_ext)):
                continue
            full = os.path.join(dp, fn)
            files[os.path.relpath(full, root_dir)] = full
    return write_vpk(out_path, files)
