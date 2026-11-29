"""Deadlock hero table: codename -> display name + model path.

Sources:
* display names: ``game/citadel/resource/localization/citadel_gc_hero_names/citadel_gc_hero_names_english.txt``
  (loose file, tokens ``"hero_necro:n" "Graves"``)
* model paths: ``scripts/heroes.vdata_c`` inside pak01 (decompiled once with Source2Viewer-CLI and
  parsed with kv3; ``m_strModelName``).  When Source2Viewer is unavailable we fall back to scanning
  pak01 for ``models/heroes_(wip|staging)/<code>/<code>.vmdl_c``.

Results are cached (memory + optional JSON file keyed by pak01_dir.vpk size/mtime).
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

from ..formats import kv3, vpk
from . import paths
from ._run import ToolError, run_tool

_CACHE: Dict[str, List["Hero"]] = {}
_TOKEN = re.compile(r'^\s*"(hero_[A-Za-z0-9_]+):n"\s+"([^"]*)"', re.M)


class Hero(object):
    __slots__ = ("codename", "display_name", "model_path", "disabled", "in_development", "hero_id")

    def __init__(self, codename: str, display_name: str, model_path: str,
                 disabled: bool = False, in_development: bool = False, hero_id: int = -1):
        self.codename = codename            # "hero_necro"
        self.display_name = display_name    # "Graves"
        self.model_path = model_path        # "models/heroes_wip/necro/necro.vmdl_c"
        self.disabled = disabled
        self.in_development = in_development
        self.hero_id = hero_id

    @property
    def short_name(self) -> str:
        """Folder-style id: ``necro``."""
        return self.codename[5:] if self.codename.startswith("hero_") else self.codename

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}

    def __repr__(self):
        return "Hero(%s -> %r, %s)" % (self.codename, self.display_name, self.model_path)

    def __eq__(self, o):
        return isinstance(o, Hero) and self.to_dict() == o.to_dict()


def parse_hero_names(text: str) -> Dict[str, str]:
    """``{"hero_necro": "Graves"}`` from the localization file text (``_search``/``_sort`` skipped)."""
    names: Dict[str, str] = {}
    for code, val in _TOKEN.findall(text):
        if code.endswith(("_search", "_sort")):
            continue
        names[code] = val
    return names


def load_hero_names(deadlock_root: str, language: str = "english") -> Dict[str, str]:
    f = os.path.join(paths.deadlock_game_dir(deadlock_root), "resource", "localization",
                     "citadel_gc_hero_names", "citadel_gc_hero_names_%s.txt" % language)
    if not os.path.isfile(f) and language != "english":
        return load_hero_names(deadlock_root, "english")
    try:
        with open(f, "r", encoding="utf-8-sig", errors="replace") as fh:
            return parse_hero_names(fh.read())
    except OSError:
        return {}


def _pak_stamp(deadlock_root: str) -> str:
    st = os.stat(paths.deadlock_pak01(deadlock_root))
    return "%d:%d" % (st.st_size, int(st.st_mtime))


def _model_from_vdata(vdata_text_path: str) -> Dict[str, dict]:
    doc = kv3.load(vdata_text_path)
    out: Dict[str, dict] = {}
    for key, val in doc.root.items():
        if not (key.startswith("hero_") and isinstance(val, dict)) or key == "hero_base":
            continue
        mdl = val.get("m_strModelName")
        mdl = mdl.value if isinstance(mdl, kv3.Typed) else mdl
        out[key] = {
            "model": mdl or "",
            "disabled": bool(val.get("m_bDisabled", False)),
            "dev": bool(val.get("m_bInDevelopment", False)),
            "id": int(val.get("m_HeroID", -1)),
        }
    return out


def _vdata_info(deadlock_root: str, s2v: Optional[str], cache_dir: str) -> Dict[str, dict]:
    exe = s2v or paths.find_source2viewer()
    if not exe:
        return {}
    out_dir = os.path.join(cache_dir, "heroes_vdata")
    target = os.path.join(out_dir, "scripts", "heroes.vdata")
    stamp_f = os.path.join(out_dir, "stamp.txt")
    stamp = _pak_stamp(deadlock_root)
    ok = os.path.isfile(target) and os.path.isfile(stamp_f) and open(stamp_f).read() == stamp
    if not ok:
        os.makedirs(out_dir, exist_ok=True)
        try:
            run_tool([exe, "-i", paths.deadlock_pak01(deadlock_root), "-f", "scripts/heroes.vdata_c",
                      "-d", "-o", out_dir], cwd=out_dir, timeout=300)
        except ToolError:
            return {}
        if not os.path.isfile(target):
            return {}
        with open(stamp_f, "w") as f:
            f.write(stamp)
    try:
        return _model_from_vdata(target)
    except (kv3.KV3Error, OSError):
        return {}


def _scan_models(deadlock_root: str) -> Dict[str, str]:
    """Fallback: ``{codename: model path}`` found by name in pak01."""
    r = vpk.VpkReader(paths.deadlock_pak01(deadlock_root))
    found: Dict[str, str] = {}
    pat = re.compile(r"^models/heroes_(?:wip|staging)/([a-z0-9_]+)/([a-z0-9_]+)\.vmdl_c$")
    for p in r.list("models/heroes_"):
        m = pat.match(p)
        if m and m.group(1) == m.group(2):
            found["hero_" + m.group(1)] = p
    return found


def list_heroes(deadlock_root: str, s2v: Optional[str] = None, cache_dir: Optional[str] = None,
                include_unreleased: bool = False, refresh: bool = False) -> List[Hero]:
    """Heroes with a display name and an existing model, sorted by display name.

    ``include_unreleased`` also returns disabled / in-development entries (placeholder models).
    """
    key = "%s|%s|%s" % (os.path.abspath(deadlock_root), _pak_stamp(deadlock_root), include_unreleased)
    if not refresh and key in _CACHE:
        return list(_CACHE[key])
    cache_dir = cache_dir or paths.default_cache_dir()
    cache_file = os.path.join(cache_dir, "heroes_cache.json")
    if cache_file and not refresh and os.path.isfile(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                blob = json.load(f)
            if blob.get("key") == key:
                res = [Hero(**h) for h in blob["heroes"]]
                _CACHE[key] = res
                return list(res)
        except (OSError, ValueError, TypeError, KeyError):
            pass

    names = load_hero_names(deadlock_root)
    info = _vdata_info(deadlock_root, s2v, cache_dir)
    reader = vpk.VpkReader(paths.deadlock_pak01(deadlock_root))
    scanned = _scan_models(deadlock_root) if not info else {}
    heroes: List[Hero] = []
    for code in sorted(set(info) | set(scanned)):
        meta = info.get(code, {})
        model = meta.get("model", "") or scanned.get(code, "")
        if model.endswith(".vmdl"):
            model += "_c"
        if not model or model not in reader:
            continue
        if code not in names:
            continue
        disabled, dev = meta.get("disabled", False), meta.get("dev", False)
        if (disabled or dev) and not include_unreleased:
            continue
        heroes.append(Hero(code, names[code], model, disabled, dev, meta.get("id", -1)))
    heroes.sort(key=lambda h: h.display_name.lower())
    _CACHE[key] = heroes
    try:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump({"key": key, "heroes": [h.to_dict() for h in heroes]}, f, indent=1)
    except OSError:
        pass
    return list(heroes)


def find_hero(heroes: List[Hero], name: str) -> Optional[Hero]:
    """Lookup by codename ("hero_necro"/"necro") or display name ("Graves"), case-insensitive."""
    n = name.lower()
    for h in heroes:
        if n in (h.codename.lower(), h.short_name.lower(), h.display_name.lower()):
            return h
    return None
