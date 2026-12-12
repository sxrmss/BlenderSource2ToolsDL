"""Updates from GitHub releases: a quiet check at startup, a prompt, and an install through Blender's own
extension installer (so the update replaces this extension cleanly).

The network work runs on a thread; results come back through ``bpy.app.timers`` on the main thread.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import zipfile

import bpy

from ..core import __version__
from ..core.pipeline import updater
from . import state

ADDON_PACKAGE = __package__.rsplit(".", 1)[0]     # bl_ext.<repo>.source2_tools when installed
STATE = {"release": None, "checking": False, "message": ""}
EXT_ID = "source2_tools"


def repo_module():
    """Extension repository this add-on is installed in (``bl_ext.<repo>.source2_tools``), or ''."""
    parts = (ADDON_PACKAGE or "").split(".")
    return parts[1] if len(parts) >= 3 and parts[0] == "bl_ext" else ""


def can_install():
    return bool(repo_module()) and not updater.is_dev_checkout()


def _tag_redraw():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()


def _record_prompt(rel):
    st = state.settings()
    st.set("update_prompted", rel["version"])
    st.set("update_last_prompt", time.time())
    try:
        st.save()
    except OSError:
        pass


def check_async(manual=False):
    """Check GitHub on a thread; the result lands in ``STATE`` (and a popup for a wanted release)."""
    if STATE["checking"]:
        return
    STATE["checking"] = True
    box = {}

    def work():
        try:
            box["rel"] = updater.check()
        except updater.UpdateError as e:
            box["err"] = str(e)
        except Exception as e:  # noqa: BLE001 - never break Blender over an update check
            box["err"] = str(e)

    t = threading.Thread(target=work, name="source2_update_check", daemon=True)
    t.start()

    def poll():
        if t.is_alive():
            return 0.5
        STATE["checking"] = False
        if "err" in box:
            msg = "Update check failed: %s" % box["err"]
            print("[Source2] " + msg)
            if manual:                              # being offline is no news at startup
                STATE["message"] = msg
        else:
            rel = box.get("rel")
            st = state.settings()
            if updater.wants(rel, st, manual=manual):
                STATE["release"] = rel
                STATE["message"] = "Source2 Tools %s is out (you have %s)." % (rel["version"], __version__)
                if manual or updater.should_prompt(rel, st):
                    _record_prompt(rel)
                    _popup()
            elif manual:
                STATE["message"] = "You're on the latest version (%s)." % __version__
        _tag_redraw()
        return None

    bpy.app.timers.register(poll, first_interval=0.5)


def _popup():
    try:
        win = bpy.context.window_manager.windows[0]
        with bpy.context.temp_override(window=win, screen=win.screen):
            bpy.ops.source2.update_prompt("INVOKE_DEFAULT")
    except Exception as e:  # noqa: BLE001 - the sidebar banner still shows it
        print("[Source2] update prompt not shown: %s" % e)


def check_on_startup():
    """Registered from ``register()``: one check per start for installed copies (not in background / git checkouts)."""
    if bpy.app.background or os.environ.get("S2_NO_UPDATE_CHECK") or updater.is_dev_checkout():
        return
    if not state.settings().get("update_check", True):
        return

    def later():
        check_async(manual=False)
        return None
    bpy.app.timers.register(later, first_interval=5.0, persistent=False)


def skip(rel):
    st = state.settings()
    st.set("update_skip", rel["version"])
    st.save()
    STATE["release"] = None
    STATE["message"] = ""


def _check_zip(path):
    """The downloaded file must be this extension (``blender_manifest.toml`` with our id)."""
    with zipfile.ZipFile(path) as z:
        man = [n for n in z.namelist() if n.endswith("blender_manifest.toml") and n.count("/") <= 1]
        if not man:
            raise updater.UpdateError("the download isn't a Blender extension")
        txt = z.read(man[0]).decode("utf-8", "replace")
    if 'id = "%s"' % EXT_ID not in txt:
        raise updater.UpdateError("the download is a different extension")


def install(rel, op=None):
    """Download ``rel`` and install it over this extension with Blender's extension installer."""
    if not can_install():
        raise state.UserError("This copy isn't installed as an extension (a git checkout?): update it with git.")
    tmp = tempfile.mkdtemp(prefix="s2_dl_")
    wm = bpy.context.window_manager
    wm.progress_begin(0, 100)
    try:
        zp = updater.download(rel, tmp, progress=lambda f: wm.progress_update(int(f * 100)))
        _check_zip(zp)
        bpy.ops.extensions.package_install_files(filepath=zp, repo=repo_module(), enable_on_install=True,
                                                 overwrite=True)
    finally:
        wm.progress_end()
        shutil.rmtree(tmp, ignore_errors=True)
    st = state.settings()
    st.set("update_skip", "")
    st.save()
    STATE["release"] = None
    STATE["message"] = "Updated to %s. Restart Blender to finish." % rel["version"]
    return rel["version"]
