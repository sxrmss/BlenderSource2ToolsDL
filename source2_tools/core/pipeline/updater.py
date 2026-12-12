"""Self-update from GitHub releases.

No Maya imports.  The Maya side (dialogs, background check) lives in ``source2_tools.ui.update``.

A release is a GitHub release whose tag is ``v<version>`` with the zip built by ``tools/build_release.py``
(``Source2Tools_Maya_v<version>.zip``) attached.  Updating swaps the files of the installed module folder
(the one holding ``plug-ins``, ``scripts``, ``icons``) for the ones in the zip.  The old files are kept in
``<module>.previous`` and put back if anything goes wrong.  Git checkouts are never touched.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from typing import Callable, Dict, Optional, Tuple
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .. import __version__
from .paths import MODULE_ROOT

GITHUB_REPO = "sxrmss/deadlock_blender"
ASSET_RE = re.compile(r"^Source2Tools_Blender_v[\w.\-]+\.zip$", re.I)
PROMPT_INTERVAL = 24 * 3600
USER_AGENT = "Source2Tools-Blender-updater"
SKIP_DIRS = {"__pycache__"}


class UpdateError(RuntimeError):
    """An update could not be checked, downloaded or installed (message is shown to the user)."""


# --------------------------------------------------------------------------- versions
def parse_version(text: str) -> Tuple[int, ...]:
    """``"v0.10.2"`` -> ``(0, 10, 2)``.  Anything after the numbers (``-beta``) is ignored."""
    m = re.match(r"\s*v?(\d+(?:\.\d+)*)", text or "")
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def is_newer(candidate: str, current: str = __version__) -> bool:
    a, b = parse_version(candidate), parse_version(current)
    n = max(len(a), len(b))
    return bool(a) and a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


# --------------------------------------------------------------------------- GitHub
def _get(url: str, timeout: float, opener=urlopen):
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    return opener(req, timeout=timeout)


def latest_release(repo: str = GITHUB_REPO, timeout: float = 10.0, opener=urlopen) -> Optional[Dict]:
    """The newest published (non-draft, non-prerelease) release with a plug-in zip, or ``None`` if there is none.

    Returns ``{version, tag, notes, page, asset_name, asset_url, size, sha256}``."""
    try:
        with _get("https://api.github.com/repos/%s/releases/latest" % repo, timeout, opener) as r:
            data = json.loads(r.read().decode("utf-8"))
    except HTTPError as e:
        if e.code == 404:
            return None
        raise UpdateError("GitHub answered %d while checking for updates" % e.code)
    except (OSError, ValueError) as e:
        raise UpdateError("couldn't reach GitHub to check for updates (%s)" % e)
    asset = next((a for a in data.get("assets") or [] if ASSET_RE.match(a.get("name", ""))), None)
    if not asset:
        return None
    digest = asset.get("digest") or ""
    return {
        "version": ".".join(str(x) for x in parse_version(data.get("tag_name", ""))),
        "tag": data.get("tag_name", ""),
        "notes": (data.get("body") or "").strip(),
        "page": data.get("html_url", ""),
        "asset_name": asset["name"],
        "asset_url": asset["browser_download_url"],
        "size": int(asset.get("size") or 0),
        "sha256": digest[7:].lower() if digest.lower().startswith("sha256:") else "",
    }


def check(current: str = __version__, repo: str = GITHUB_REPO, timeout: float = 10.0, opener=urlopen) -> Optional[Dict]:
    """The latest release if it is newer than ``current``, else ``None``."""
    rel = latest_release(repo, timeout, opener)
    return rel if rel and is_newer(rel["version"], current) else None


def download(rel: Dict, dest_dir: str, progress: Optional[Callable[[float], None]] = None,
             timeout: float = 60.0, opener=urlopen) -> str:
    """Download the release zip into ``dest_dir`` and verify its sha256 (when GitHub gives one)."""
    out = os.path.join(dest_dir, os.path.basename(rel["asset_name"]))
    h = hashlib.sha256()
    done = 0
    try:
        with _get(rel["asset_url"], timeout, opener) as r, open(out, "wb") as f:
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if progress and rel.get("size"):
                    progress(min(1.0, done / float(rel["size"])))
    except (OSError, ValueError) as e:
        raise UpdateError("download failed (%s)" % e)
    if rel.get("sha256") and h.hexdigest() != rel["sha256"]:
        os.remove(out)
        raise UpdateError("the downloaded file is damaged (checksum mismatch); try again")
    return out


# --------------------------------------------------------------------------- installing
def is_dev_checkout(module_root: str = MODULE_ROOT) -> bool:
    """True when the module runs from a git checkout (update those with git, not here)."""
    d = os.path.abspath(module_root)
    while True:
        if os.path.exists(os.path.join(d, ".git")):
            return True
        parent = os.path.dirname(d)
        if parent == d:
            return False
        d = parent


def _extract(zip_path: str, dest: str) -> None:
    root = os.path.realpath(dest)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            target = os.path.realpath(os.path.join(root, name))
            if os.path.commonpath([root, target]) != root:
                raise UpdateError("the update zip contains an unsafe path: %s" % name)
        z.extractall(root)


def find_module(folder: str) -> Optional[str]:
    """The ``source2_tools`` module folder inside an extracted release."""
    for dirpath, dirs, _files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if os.path.isfile(os.path.join(dirpath, "plug-ins", "source2_tools_plugin.py")) and \
                os.path.isfile(os.path.join(dirpath, "scripts", "source2_tools", "__init__.py")):
            return dirpath
    return None


def module_version(module_dir: str) -> str:
    with open(os.path.join(module_dir, "scripts", "source2_tools", "__init__.py"), encoding="utf-8") as f:
        m = re.search(r'__version__\s*=\s*"([^"]+)"', f.read())
    return m.group(1) if m else ""


def _files(root: str):
    out = set()
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            out.add(os.path.relpath(os.path.join(dirpath, f), root))
    return out


def _mirror(src: str, dst: str) -> None:
    """Make ``dst`` hold exactly the files of ``src`` (``__pycache__`` folders are dropped)."""
    for rel in _files(dst) - _files(src):
        os.remove(os.path.join(dst, rel))
    for rel in _files(src):
        out = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copy2(os.path.join(src, rel), out)
    for dirpath, dirs, _files_ in os.walk(dst, topdown=False):
        for d in dirs:
            p = os.path.join(dirpath, d)
            if d in SKIP_DIRS:
                shutil.rmtree(p, ignore_errors=True)
            elif not os.listdir(p):
                os.rmdir(p)


def apply_update(zip_path: str, module_root: str = MODULE_ROOT) -> str:
    """Install the release zip over ``module_root``.  Returns the new version.

    The README and pictures next to the module (an unzipped release folder) are refreshed too."""
    if is_dev_checkout(module_root):
        raise UpdateError("this copy runs from a git checkout (%s); update it with git instead" % module_root)
    stage = tempfile.mkdtemp(prefix="s2_update_")
    try:
        _extract(zip_path, stage)
        new = find_module(stage)
        if not new:
            raise UpdateError("the update zip doesn't contain the Source2 Tools module")
        version = module_version(new)
        backup = os.path.abspath(module_root) + ".previous"
        if os.path.isdir(backup):
            shutil.rmtree(backup)
        shutil.copytree(module_root, backup, ignore=shutil.ignore_patterns(*SKIP_DIRS))
        try:
            _mirror(new, module_root)
        except Exception as e:
            try:
                _mirror(backup, module_root)
            except Exception:
                raise UpdateError("update failed (%s) and the old files couldn't be restored; copy them back "
                                  "from %s" % (e, backup))
            raise UpdateError("update failed, nothing changed (%s). Close any Source2 tool that's running and "
                              "try again" % e)
        parent, new_parent = os.path.dirname(os.path.abspath(module_root)), os.path.dirname(new)
        if os.path.isfile(os.path.join(parent, "README.md")) and os.path.isfile(os.path.join(new_parent, "README.md")):
            shutil.copy2(os.path.join(new_parent, "README.md"), os.path.join(parent, "README.md"))
            if os.path.isdir(os.path.join(new_parent, "images")):
                shutil.copytree(os.path.join(new_parent, "images"), os.path.join(parent, "images"), dirs_exist_ok=True)
        return version
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# --------------------------------------------------------------------------- startup check bookkeeping
def should_prompt(rel: Dict, settings, now: Optional[float] = None) -> bool:
    """Open the window about ``rel``?  Once a day per version: it's checked on every start."""
    if rel["version"] != settings.get("update_prompted", ""):
        return True
    try:
        last = float(settings.get("update_last_prompt") or 0)
    except (TypeError, ValueError):
        last = 0.0
    return not 0 <= (time.time() if now is None else now) - last < PROMPT_INTERVAL


def wants(rel: Optional[Dict], settings, manual: bool = False) -> bool:
    """Show ``rel`` to the user?  Automatic checks stay quiet about a version they chose to skip."""
    return bool(rel) and (manual or rel["version"] != settings.get("update_skip", ""))


__all__ = ["GITHUB_REPO", "UpdateError", "parse_version", "is_newer", "latest_release", "check", "download",
           "is_dev_checkout", "find_module", "module_version", "apply_update", "should_prompt", "wants"]
