"""Shared UI helpers: settings, the current hero / model / fit / swap, progress and messages."""
from __future__ import annotations

import contextlib
import os

import bpy

from ..bl import groups
from ..core.pipeline import paths

DEFAULT_MAP = "valvebiped_to_deadlock"
_SETTINGS = {"obj": None}


class UserError(RuntimeError):
    """Something the user has to do first; shown as a plain message."""


def settings(reload=False):
    if _SETTINGS["obj"] is None or reload:
        _SETTINGS["obj"] = paths.Settings()
    return _SETTINGS["obj"]


def workspace_dir():
    st = settings()
    ws = st.get("workspace") or os.path.join(os.path.dirname(paths.default_settings_path()), "workspace")
    os.makedirs(ws, exist_ok=True)
    return ws


def hero(required=True):
    col = groups.find_group("hero")
    if col is None and required:
        raise UserError("Import a hero first (Hero panel).")
    return col


def custom(required=True):
    col = groups.find_group("custom")
    if col is None and required:
        raise UserError("Import your model first (Model panel).")
    return col


def swap(required=True):
    h = hero(False)
    col = groups.find_group("swap", h.get(groups.ATTR_CODE) if h is not None else None) or groups.find_group("swap")
    if col is None and required:
        raise UserError("Bind the model first (Weights panel).")
    return col


def fit(required=True):
    h = hero(False)
    code = h.get(groups.ATTR_CODE) if h is not None else None
    col = groups.find_group("fit", code) or groups.find_group("fit")
    arm = groups.armature_of(col) if col is not None else None
    if arm is None and required:
        raise UserError("Fit the skeleton first (Fit panel).")
    return arm


def selected_meshes(context):
    return [o for o in context.selected_objects if o.type == "MESH"]


def active_bone(context):
    """(armature object, bone name) of the active bone in pose or edit mode."""
    obj = context.active_object
    if obj is None or obj.type != "ARMATURE":
        raise UserError("Select a bone of the fit skeleton.")
    b = obj.data.bones.active
    if obj.mode == "EDIT" and obj.data.edit_bones.active is not None:
        return obj, obj.data.edit_bones.active.name
    if b is None:
        raise UserError("Select a bone of the fit skeleton.")
    return obj, b.name


def log_to(op):
    """A log callable that prints to the console and keeps the last lines for the sidebar."""
    lines = []

    def log(msg):
        print("[Source2] %s" % msg)
        lines.append(str(msg))
        bpy.context.window_manager["s2_log"] = "\n".join(lines[-40:])
    return log


@contextlib.contextmanager
def progress(label):
    """``with progress("Import"):`` gives a ``(fraction, text)`` callback driving Blender's progress bar."""
    wm = bpy.context.window_manager
    wm.progress_begin(0, 100)

    def cb(frac, text=""):
        wm.progress_update(int(max(0.0, min(1.0, frac or 0.0)) * 100))
        if text:
            print("[Source2] %s: %s" % (label, text))
    try:
        yield cb
    finally:
        wm.progress_end()


def run(op, label, fn):
    """Run ``fn()`` for an operator: UserError -> warning, other errors -> error with traceback in the console."""
    import traceback
    try:
        out = fn()
    except UserError as e:
        op.report({"WARNING"}, str(e))
        return {"CANCELLED"}
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        op.report({"ERROR"}, "%s failed: %s: %s (details in the system console)" % (label, type(e).__name__, e))
        return {"CANCELLED"}
    if isinstance(out, str) and out:
        op.report({"INFO"}, out)
    return {"FINISHED"}

def physics_feel(p):
    """The physics sliders, as ``core.physics.preset`` takes them: ``{kind: {slider: value}}``."""
    from ..core import physics as P
    return {k: {f: getattr(p, "phys_%s_%s" % (f, k)) for f in P.FEELS} for k in P.KINDS}

_groups_of = {}             # vmdl path -> (its time, body groups): menus read this on every redraw


def body_groups():
    """The parts the game switches between on the imported hero: ``[(group, [choices])]``."""
    import os
    from ..bl import hero_workflow as hw
    from ..core.pipeline import vmdl
    path = hw.hero_info(hero(False)).get("vmdl", "")
    if not os.path.isfile(path):
        return []
    t = os.path.getmtime(path)
    if _groups_of.get(path, (None,))[0] != t:
        _groups_of[path] = (t, vmdl.body_groups(vmdl.load(path)))
    return _groups_of[path][1]
