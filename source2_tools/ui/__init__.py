"""Sidebar (3D View > N panel > Source2), operators, material panel and the update check."""
from __future__ import annotations

import bpy

from . import ops_anim, ops_check, ops_main, ops_physics, ops_rig, panels, props, update

_MODULES = (ops_main, ops_rig, ops_physics, ops_check, ops_anim, panels)


def register():
    props.register()
    for m in _MODULES:
        for c in m.CLASSES:
            bpy.utils.register_class(c)
    update.check_on_startup()


def unregister():
    for m in reversed(_MODULES):
        for c in reversed(m.CLASSES):
            try:
                bpy.utils.unregister_class(c)
            except RuntimeError:
                pass
    props.unregister()
