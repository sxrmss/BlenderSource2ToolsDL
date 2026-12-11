"""Collect compiled files, pack ``pakNN_dir.vpk`` and install into ``<Deadlock>/game/citadel/addons``.

What ships (ONLY):
  * the hero ``*.vmdl_c``
  * custom materials we compiled: ``*.vmat_c`` + their ``*.vtex_c``
  * the animation clips the mod replaces: ``*.vnmclip_c`` (``pipeline.clips``)
What never ships: stub copies of original ``vmat_c`` (they are already in pak01), ``vnmskel_c`` /
``vnmgraph_c`` / ``vdata_c`` / ``vsnap_c`` and any other by-product of the CS2 compile.

Deadlock Mod Manager tracks its own files in ``addons/.dmm.json``; this module never touches that file
or any other mod's VPK (``uninstall`` only removes the exact file name it is given, and refuses names
that are not plain ``pakNN_dir.vpk``).
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import time
from typing import Dict, Iterable, List, Optional, Tuple

from ..formats import vpk
from . import paths

SHIP_EXTENSIONS = (".vmdl_c", ".vmat_c", ".vtex_c", ".vnmclip_c")
NEVER_SHIP_EXTENSIONS = (".vnmskel_c", ".vnmgraph_c", ".vdata_c", ".vsnap_c", ".vanmgrph_c")
_PAK_RE = re.compile(r"(?:^|[_\-])pak(\d+)_dir\.vpk$", re.I)
_PLAIN_PAK_RE = re.compile(r"^pak\d{2}_dir\.vpk$", re.I)


class PackageError(RuntimeError):
    pass


# --------------------------------------------------------------------------- collecting
def game_relative(game_dir: str, path: str) -> str:
    rel = os.path.relpath(path, game_dir).replace("\\", "/")
    if rel.startswith(".."):
        raise PackageError("%s is not inside %s" % (path, game_dir))
    return rel.lower()


def build_ship_list(game_dir: str, vmdl_c: str, custom_outputs: Iterable[str] = (),
                    deadlock_root: Optional[str] = None, skip_existing_textures: bool = True) -> Dict[str, str]:
    """``{vpk path: source file}`` for the VPK.

    ``custom_outputs`` are the compiled custom ``vmat_c``/``vtex_c`` (``CompileResult.custom_outputs``).
    With ``deadlock_root`` given, textures that already exist byte-identically in pak01 under the same path
    (e.g. ``materials/default/*.vtex_c`` compiled as a dependency) are not shipped again.
    """
    files: Dict[str, str] = {}
    if not vmdl_c or not os.path.isfile(vmdl_c):
        raise PackageError("compiled model not found: %r" % (vmdl_c,))
    files[game_relative(game_dir, vmdl_c)] = vmdl_c
    reader = None
    if deadlock_root and skip_existing_textures:
        pak = paths.deadlock_pak01(deadlock_root)
        if os.path.isfile(pak):
            reader = vpk.VpkReader(pak)
    for p in custom_outputs:
        low = p.lower()
        if low.endswith(NEVER_SHIP_EXTENSIONS) or not low.endswith(SHIP_EXTENSIONS):
            continue
        rel = game_relative(game_dir, p)
        if reader is not None and rel.startswith("materials/default/") and rel in reader:
            continue                                # the game's own: replacing it would change every material
        if reader is not None and rel.endswith(".vtex_c") and rel in reader:
            e = reader.entries[rel]
            if e.size == os.path.getsize(p) and e.crc == _crc_file(p):
                continue
        files[rel] = p
    return files


def _crc_file(path: str) -> int:
    import zlib
    with open(path, "rb") as f:
        return zlib.crc32(f.read()) & 0xFFFFFFFF


def stage_files(files: Dict[str, str], staging_dir: str) -> str:
    """Copy the ship list under ``staging_dir`` using game-relative paths (for inspection / --vpk_create)."""
    if os.path.isdir(staging_dir):
        shutil.rmtree(staging_dir)
    for vp, src in files.items():
        dst = os.path.join(staging_dir, *vp.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
    return staging_dir


MARKER_DIR = "source2_tools/"


def build_vpk(files: Dict[str, str], out_vpk: str, mod_name: Optional[str] = None) -> str:
    """Write the VPK.  With ``mod_name`` a marker file ``source2_tools/<mod>.txt`` is embedded so the
    package can later be recognised as ours (only such paks may be overwritten / uninstalled)."""
    if not files:
        raise PackageError("nothing to pack")
    bad = [p for p in files if p.endswith(NEVER_SHIP_EXTENSIONS) or not p.endswith(SHIP_EXTENSIONS)]
    if bad:
        raise PackageError("refusing to pack non-shippable files: " + ", ".join(bad[:5]))
    files = dict(files)
    marker_src = None
    if mod_name:
        slug = re.sub(r"[^0-9a-zA-Z_]+", "_", mod_name).strip("_").lower() or "mod"
        marker_src = out_vpk + ".marker.tmp"
        with open(marker_src, "w", encoding="utf-8") as fh:
            fh.write("source2_tools mod: %s" % slug + chr(10))
        files[MARKER_DIR + slug + ".txt"] = marker_src
    try:
        vpk.write_vpk(out_vpk, files)
    finally:
        if marker_src and os.path.isfile(marker_src):
            os.remove(marker_src)
    problems = vpk.VpkReader(out_vpk).verify()
    if problems:
        raise PackageError("written VPK failed verification: " + "; ".join(problems[:3]))
    return out_vpk


def vpk_marker(path: str) -> Optional[str]:
    """Mod name from the embedded marker of a Source2 Tools VPK, else ``None`` (foreign / unreadable)."""
    try:
        names = vpk.VpkReader(path).list(MARKER_DIR)
    except Exception:  # noqa: BLE001 - foreign or corrupt file
        return None
    for n in names:
        if n.endswith(".txt"):
            return os.path.splitext(n.rsplit("/", 1)[-1])[0]
    return None


def file_fingerprint(path: str) -> Dict[str, object]:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"size": os.path.getsize(path), "sha256": h.hexdigest()}


def is_ours(path: str, record: Optional[dict] = None, mod_name: Optional[str] = None) -> bool:
    """True when ``path`` carries our marker (and, if given, ``mod_name``) or matches ``record``
    (``{"size":..,"sha256":..}`` saved when we installed it)."""
    if not os.path.isfile(path):
        return False
    m = vpk_marker(path)
    if m is not None:
        return mod_name is None or m == re.sub(r"[^0-9a-zA-Z_]+", "_", mod_name).strip("_").lower()
    if record and record.get("sha256"):
        try:
            return file_fingerprint(path) == {"size": record.get("size"), "sha256": record.get("sha256")}
        except OSError:
            return False
    return False


# --------------------------------------------------------------------------- install
def used_pak_numbers(addons_dir: str) -> List[int]:
    nums = []
    if os.path.isdir(addons_dir):
        for fn in os.listdir(addons_dir):
            m = _PAK_RE.search(fn)
            if m:
                nums.append(int(m.group(1)))
    return sorted(nums)


def pick_pak_name(addons_dir: str, preferred: str = "pak03_dir.vpk", model_path: str = "") -> str:
    """Pick a free slot, ahead of any mounted package replacing the requested model."""
    m = _PAK_RE.search(preferred)
    start = int(m.group(1)) if m else 3
    used = set(used_pak_numbers(addons_dir))
    limit = 100
    if model_path and os.path.isdir(addons_dir):
        for name in sorted(os.listdir(addons_dir)):
            if not _PLAIN_PAK_RE.fullmatch(name):
                continue
            try:
                if model_path in vpk.VpkReader(os.path.join(addons_dir, name)):
                    limit = int(name[3:5])
                    break
            except (OSError, vpk.VpkError, struct.error, ValueError):
                continue
    for n in list(range(start, limit)) + list(range(1, min(start, limit))):
        if n not in used:
            return "pak%02d_dir.vpk" % n
    if limit < 100:
        raise PackageError("No free slot before pak%02d_dir.vpk, which already replaces %s. "
                           "Adjust the load order in your mod manager." % (limit, model_path))
    raise PackageError("no free pakNN slot in " + addons_dir)


def install_vpk(vpk_path: str, deadlock_root: str, name: Optional[str] = None, overwrite: bool = False,
                record: Optional[dict] = None, mod_name: Optional[str] = None) -> str:
    """Copy a built VPK to ``<Deadlock>/game/citadel/addons/<name>`` (name defaults to a free pakNN).

    An existing file is replaced only with ``overwrite=True`` AND when it is ours (marker / ``record``);
    another mod's pak is never overwritten.
    """
    addons = paths.deadlock_addons_dir(deadlock_root)
    if not os.path.isdir(os.path.dirname(addons)):
        raise PackageError("Deadlock game folder not found: " + os.path.dirname(addons))
    os.makedirs(addons, exist_ok=True)
    name = name or pick_pak_name(addons)
    if not _PLAIN_PAK_RE.match(name):
        raise PackageError("VPK name must look like pak03_dir.vpk, got %r" % name)
    dst = os.path.join(addons, name)
    if os.path.exists(dst):
        if not overwrite:
            raise PackageError("%s already exists (pass overwrite=True to replace)" % dst)
        if not is_ours(dst, record, mod_name):
            raise PackageError("%s belongs to another mod (no Source2 Tools marker); refusing to overwrite it" % dst)
    shutil.copyfile(vpk_path, dst)
    return dst


def uninstall(deadlock_root: str, name: str, record: Optional[dict] = None) -> bool:
    """Remove ``addons/<name>`` (a plain ``pakNN_dir.vpk`` that we installed: marker or ``record`` match).

    Returns whether a file was removed; raises :class:`PackageError` for foreign paks.
    """
    if not _PLAIN_PAK_RE.match(name):
        raise PackageError("refusing to remove %r (only plain pakNN_dir.vpk names are accepted)" % name)
    dst = os.path.join(paths.deadlock_addons_dir(deadlock_root), name)
    if not os.path.isfile(dst):
        return False
    if not is_ours(dst, record):
        raise PackageError("%s was not installed by Source2 Tools; remove it manually or with your mod manager" % name)
    os.remove(dst)
    return True


def find_installed(deadlock_root: str, mod_name: str) -> Optional[str]:
    """Name of the installed pak carrying our marker for ``mod_name`` (else ``None``)."""
    addons = paths.deadlock_addons_dir(deadlock_root)
    for n in installed_paks(deadlock_root):
        if _PLAIN_PAK_RE.match(n) and is_ours(os.path.join(addons, n), None, mod_name):
            return n
    return None


def installed_paks(deadlock_root: str) -> List[str]:
    addons = paths.deadlock_addons_dir(deadlock_root)
    if not os.path.isdir(addons):
        return []
    return sorted(f for f in os.listdir(addons) if f.lower().endswith("_dir.vpk"))


def pack_and_install(deadlock_root: str, game_dir: str, vmdl_c: str, custom_outputs: Iterable[str],
                     work_dir: str, name: Optional[str] = None, overwrite: bool = False,
                     mod_name: Optional[str] = None, record: Optional[dict] = None) -> Tuple[str, Dict[str, str]]:
    """Convenience: build the ship list, write the VPK in ``work_dir`` and install it.

    Returns ``(installed path, ship list)``.
    """
    files = build_ship_list(game_dir, vmdl_c, custom_outputs, deadlock_root)
    addons = paths.deadlock_addons_dir(deadlock_root)
    name = name or pick_pak_name(addons)
    built = build_vpk(files, os.path.join(work_dir, name), mod_name=mod_name)
    return install_vpk(built, deadlock_root, name, overwrite, record=record, mod_name=mod_name), files


# --------------------------------------------------------------------------- gameinfo.gi
_GAME_LINE = re.compile(r"^(\s*)Game(\s+)(\S+)\s*$")


def _searchpath_lines(lines: List[str]) -> Tuple[int, int]:
    start = end = -1
    for i, ln in enumerate(lines):
        if start < 0 and ln.strip().startswith("SearchPaths"):
            start = i
        elif start >= 0 and ln.strip() == "}":
            end = i
            break
    return start, end


def addons_searchpath_ok(gameinfo_text: str) -> bool:
    """True when ``Game citadel/addons`` appears before ``Game citadel`` inside SearchPaths."""
    lines = gameinfo_text.splitlines()
    s, e = _searchpath_lines(lines)
    if s < 0:
        return False
    addons_idx = citadel_idx = -1
    for i in range(s, e if e > 0 else len(lines)):
        m = _GAME_LINE.match(lines[i].split("//")[0])
        if not m:
            continue
        if m.group(3).lower() == "citadel/addons" and addons_idx < 0:
            addons_idx = i
        elif m.group(3).lower() == "citadel" and citadel_idx < 0:
            citadel_idx = i
    return addons_idx >= 0 and (citadel_idx < 0 or addons_idx < citadel_idx)


def check_addons_searchpath(deadlock_root: str) -> bool:
    try:
        with open(paths.deadlock_gameinfo(deadlock_root), "r", encoding="utf-8", errors="replace") as f:
            return addons_searchpath_ok(f.read())
    except OSError:
        return False


def patch_gameinfo_text(text: str) -> str:
    """Return ``text`` with ``Game citadel/addons`` (+ ``Mod``/``Write citadel`` when missing) inserted
    above the first ``Game citadel`` line of SearchPaths."""
    if addons_searchpath_ok(text):
        return text
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(nl)
    s, e = _searchpath_lines(lines)
    if s < 0:
        raise PackageError("SearchPaths block not found in gameinfo.gi")
    target = -1
    for i in range(s, e):
        m = _GAME_LINE.match(lines[i].split("//")[0])
        if m and m.group(3).lower() == "citadel":
            target = i
            break
    if target < 0:
        raise PackageError("'Game citadel' line not found in gameinfo.gi")
    m = _GAME_LINE.match(lines[target])
    indent, gap = m.group(1), m.group(2)
    have = {re.sub(r"\s+", " ", ln.split("//")[0].strip()).lower() for ln in lines[s:e]}
    new = [indent + "Game" + gap + "citadel/addons"]
    for key in ("Mod", "Write"):
        if "%s citadel" % key.lower() not in have:
            new.append(indent + key + " " * max(1, len("Game") + len(gap) - len(key)) + "citadel")
    lines[target:target] = new
    return nl.join(lines)


def ensure_addons_searchpath(deadlock_root: str) -> Tuple[bool, Optional[str]]:
    """Make sure gameinfo.gi mounts ``citadel/addons`` first.  Backs the file up before changing it.

    Returns ``(changed, backup path or None)``.  Valve overwrites gameinfo.gi on updates, so call this
    again after a game update.  (Deadlock Mod Manager users already have the entry.)
    """
    gi = paths.deadlock_gameinfo(deadlock_root)
    with open(gi, "r", encoding="utf-8", errors="replace", newline="") as f:
        text = f.read()
    if addons_searchpath_ok(text):
        return False, None
    patched = patch_gameinfo_text(text)
    backup = "%s.s2tools_%s.bak" % (gi, time.strftime("%Y%m%d_%H%M%S"))
    shutil.copyfile(gi, backup)
    with open(gi, "w", encoding="utf-8", newline="") as f:
        f.write(patched)
    return True, backup
