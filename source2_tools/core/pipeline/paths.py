"""Locate Steam libraries, Deadlock, CS2 (+ resourcecompiler) and Source2Viewer-CLI; persist settings.

No Maya imports.  Everything returns plain ``str`` paths (or ``None`` when not found).

Settings keys (all optional, user overrides win over auto-discovery)::

    deadlock_root, cs2_root, source2viewer, addon_name, pak_name (empty = pick a free slot), installed_paks ({pak: {mod,size,sha256}}), workspace,
    update_check (check on startup), update_skip (version the user skipped),
    update_prompted (version last asked about), update_last_prompt (when, epoch seconds)
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Dict, List, Optional

DEADLOCK_APPID = 1422450
CS2_APPID = 730
DEFAULT_ADDON = "dlblend_work"

_HERE = os.path.dirname(os.path.abspath(__file__))
# <add-on root>/core/pipeline/paths.py -> add-on root is 2 levels up
MODULE_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(MODULE_ROOT, ".."))


class ToolNotFound(RuntimeError):
    """A required external tool/game install could not be located."""


# --------------------------------------------------------------------------- VDF (KeyValues1)
def parse_vdf(text: str) -> dict:
    """Minimal Valve KeyValues1 parser (enough for libraryfolders.vdf / appmanifest)."""
    tokens = re.findall(r'"((?:[^"\\]|\\.)*)"|([{}])', text)
    pos = 0

    def parse_obj() -> dict:
        nonlocal pos
        obj: dict = {}
        while pos < len(tokens):
            s, brace = tokens[pos]
            if brace == "}":
                pos += 1
                return obj
            key = s
            pos += 1
            if pos >= len(tokens):
                break
            s2, brace2 = tokens[pos]
            if brace2 == "{":
                pos += 1
                obj[key] = parse_obj()
            else:
                obj[key] = s2.replace("\\\\", "\\")
                pos += 1
        return obj

    return parse_obj()


def _read_vdf(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return parse_vdf(f.read())
    except (OSError, ValueError):
        return {}


# --------------------------------------------------------------------------- Steam
def steam_path() -> Optional[str]:
    """Steam install dir from the registry (HKCU\\Software\\Valve\\Steam SteamPath) or defaults."""
    cands: List[str] = []
    if sys.platform == "win32":
        try:
            import winreg  # type: ignore
            for hive, sub, val in (
                (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath"),
            ):
                try:
                    with winreg.OpenKey(hive, sub) as k:
                        cands.append(winreg.QueryValueEx(k, val)[0])
                except OSError:
                    pass
        except ImportError:
            pass
    cands += [r"C:\Program Files (x86)\Steam", r"C:\Program Files\Steam"]
    for c in cands:
        c = os.path.normpath(c)
        if os.path.isdir(os.path.join(c, "steamapps")):
            return c
    return None


def steam_libraries() -> List[str]:
    """All Steam library roots (each contains ``steamapps``)."""
    libs: List[str] = []
    sp = steam_path()
    if sp:
        libs.append(sp)
        data = _read_vdf(os.path.join(sp, "steamapps", "libraryfolders.vdf"))
        root = data.get("libraryfolders", data)
        for key, val in root.items():
            p = val.get("path") if isinstance(val, dict) else (val if key.isdigit() else None)
            if p:
                p = os.path.normpath(p)
                if os.path.isdir(os.path.join(p, "steamapps")) and                         os.path.normcase(p) not in [os.path.normcase(x) for x in libs]:
                    libs.append(p)
    return libs


def find_app_dir(appid: int) -> Optional[str]:
    """Install directory of a Steam app (uses appmanifest_<id>.acf ``installdir``)."""
    for lib in steam_libraries():
        acf = os.path.join(lib, "steamapps", "appmanifest_%d.acf" % appid)
        if os.path.isfile(acf):
            data = _read_vdf(acf).get("AppState", {})
            inst = data.get("installdir")
            if inst:
                d = os.path.join(lib, "steamapps", "common", inst)
                if os.path.isdir(d):
                    return d
    return None


def find_deadlock() -> Optional[str]:
    return find_app_dir(DEADLOCK_APPID)


def find_cs2() -> Optional[str]:
    return find_app_dir(CS2_APPID)


# --------------------------------------------------------------------------- derived paths
def deadlock_game_dir(deadlock_root: str) -> str:
    return os.path.join(deadlock_root, "game", "citadel")


def deadlock_addons_dir(deadlock_root: str) -> str:
    return os.path.join(deadlock_game_dir(deadlock_root), "addons")


def deadlock_pak01(deadlock_root: str) -> str:
    return os.path.join(deadlock_game_dir(deadlock_root), "pak01_dir.vpk")


def deadlock_shaders_vpk(deadlock_root: str) -> str:
    return os.path.join(deadlock_game_dir(deadlock_root), "shaders_pc_dir.vpk")


def deadlock_gameinfo(deadlock_root: str) -> str:
    return os.path.join(deadlock_game_dir(deadlock_root), "gameinfo.gi")


def resourcecompiler(cs2_root: str) -> str:
    return os.path.join(cs2_root, "game", "bin", "win64", "resourcecompiler.exe")


def cs2_content_addon(cs2_root: str, addon: str) -> str:
    return os.path.join(cs2_root, "content", "csgo_addons", addon)


def cs2_game_addon(cs2_root: str, addon: str) -> str:
    return os.path.join(cs2_root, "game", "csgo_addons", addon)


def find_source2viewer(user_path: Optional[str] = None) -> Optional[str]:
    """Source2Viewer-CLI.exe: user path, <module root>/bin, repo dev copy, PATH."""
    cands: List[str] = []
    if user_path:
        cands.append(user_path)
    exe = "Source2Viewer-CLI.exe" if sys.platform == "win32" else "Source2Viewer-CLI"
    cands.append(os.path.join(MODULE_ROOT, "bin", exe))
    cands.append(os.path.join(REPO_ROOT, "tools", "Source2Viewer-CLI", exe))
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if d:
            cands.append(os.path.join(d, exe))
    for c in cands:
        if c and os.path.isfile(c):
            return os.path.abspath(c)
    return None


# --------------------------------------------------------------------------- settings
def default_settings_path() -> str:
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "source2_tools_blender", "settings.json")


def default_cache_dir() -> str:
    return os.path.join(os.path.dirname(default_settings_path()), "cache")


class Settings(object):
    """JSON-backed settings.  ``Settings(path)`` loads if the file exists; ``save()`` writes it."""

    DEFAULTS: Dict[str, object] = {
        "deadlock_root": "", "cs2_root": "", "source2viewer": "",
        "addon_name": DEFAULT_ADDON, "pak_name": "", "installed_paks": {}, "workspace": "",
        "update_check": True, "update_skip": "", "update_prompted": "", "update_last_prompt": 0,
    }

    def __init__(self, path: Optional[str] = None):
        self.path = path or default_settings_path()
        self.data: Dict[str, object] = dict(self.DEFAULTS)
        self.load()

    def load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self.data.update(loaded)
        except (OSError, ValueError):
            pass

    def save(self) -> None:
        d = os.path.dirname(self.path)
        if d and not os.path.isdir(d):
            os.makedirs(d)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, sort_keys=True)

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def set(self, key: str, value) -> None:
        self.data[key] = value

    def __getitem__(self, k):
        return self.data[k]

    def __setitem__(self, k, v):
        self.data[k] = v

    # -- resolved locations (override > auto-detect)
    def deadlock_root(self) -> Optional[str]:
        p = self.get("deadlock_root")
        return p if p and os.path.isdir(p) else find_deadlock()

    def cs2_root(self) -> Optional[str]:
        p = self.get("cs2_root")
        return p if p and os.path.isdir(p) else find_cs2()

    def source2viewer(self) -> Optional[str]:
        return find_source2viewer(self.get("source2viewer") or None)

    def require(self) -> Dict[str, str]:
        """Return resolved {deadlock_root, cs2_root, source2viewer, resourcecompiler} or raise."""
        dl, cs, s2v = self.deadlock_root(), self.cs2_root(), self.source2viewer()
        missing = [n for n, v in (("Deadlock", dl), ("Counter-Strike 2", cs), ("Source2Viewer-CLI", s2v)) if not v]
        if missing:
            raise ToolNotFound("Not found: " + ", ".join(missing) + ". Set the paths in Source2 settings.")
        rc = resourcecompiler(cs)
        if not os.path.isfile(rc):
            raise ToolNotFound("resourcecompiler.exe not found (install CS2 Workshop Tools): " + rc)
        return {"deadlock_root": dl, "cs2_root": cs, "source2viewer": s2v, "resourcecompiler": rc}
