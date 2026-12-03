"""Operators: validation, UV / texture checks, UV snapshot, checker preview, hero textures."""
from __future__ import annotations

import json
import os

import bpy

from ..bl import groups, hero_workflow as hw, shader_preview, textures, validate
from . import state


def _check_meshes(context):
    """Meshes to check: the swap, else the custom model, else the selection."""
    for col in (state.swap(False), state.custom(False)):
        if col is not None and groups.meshes_of(col):
            return groups.meshes_of(col)
    sel = state.selected_meshes(context)
    if not sel:
        raise state.UserError("Nothing to check: import and bind your model first, or select meshes.")
    return sel


def _put(p, severity, message, items):
    it = p.issues.add()
    it.severity, it.message, it.items = severity, message, json.dumps(items)


class SOURCE2_OT_validate(bpy.types.Operator):
    """Check everything that would break the mod: bones, weights, UVs, materials"""
    bl_idname = "source2.validate"
    bl_label = "Validate"

    def execute(self, context):
        p = context.scene.source2

        def go():
            sw = state.swap(False)
            issues = hw.validate_swap(sw) if sw is not None else validate.validate_meshes(
                _check_meshes(context), None, selection=False)
            p.issues.clear()
            for sev, msg, comps in issues:
                _put(p, sev, msg, {"components": [list(c) if isinstance(c, (list, tuple)) else [c] for c in comps]})
            errs = sum(1 for s, _m, _c in issues if s == validate.ERROR)
            if not issues:
                return "All good: nothing to fix."
            return "%d problem(s), %d to fix" % (len(issues), errs)
        return state.run(self, "Validate", go)


class SOURCE2_OT_check_uvs(bpy.types.Operator):
    """List UV and texture problems: missing UVs, squashed or overlapping UVs, missing textures"""
    bl_idname = "source2.check_uvs"
    bl_label = "Check UVs & textures"

    def execute(self, context):
        p = context.scene.source2

        def go():
            meshes = _check_meshes(context)
            found = textures.check_uvs(meshes) + textures.check_textures(meshes)
            p.issues.clear()
            for c in found:
                _put(p, c.level, "%s%s" % (c.title, (": " + c.message) if c.message else ""), {"faces": c.items})
            return "%d finding(s)" % len(found) if found else "No UV or texture problems."
        return state.run(self, "Check UVs", go)


class SOURCE2_OT_select_issue(bpy.types.Operator):
    """Select what the problem is about"""
    bl_idname = "source2.select_issue"
    bl_label = "Select"

    def execute(self, context):
        p = context.scene.source2

        def go():
            if not (0 <= p.issue_index < len(p.issues)):
                raise state.UserError("Pick a line in the list.")
            data = json.loads(p.issues[p.issue_index].items or "{}")
            if data.get("faces"):
                textures.select_items([textures.CheckItem("sel", "info", "", items=data["faces"])])
            elif data.get("components"):
                validate.select_components([tuple(c) if len(c) > 1 else c[0] for c in data["components"]])
            else:
                return "Nothing to select for this one."
            return None
        return state.run(self, "Select", go)


class SOURCE2_OT_hero_textures(bpy.types.Operator):
    """Show the hero with their real textures (extracted from the game the first time)"""
    bl_idname = "source2.hero_textures"
    bl_label = "Hero textures"

    def execute(self, context):
        def go():
            hero = state.hero()
            with state.progress("Hero textures"):
                n = textures.load_hero_textures(hero, state.settings().deadlock_root(), log=state.log_to(self))
            return "Hero textures loaded (%s)" % n
        return state.run(self, "Hero textures", go)


class SOURCE2_OT_uv_editor(bpy.types.Operator):
    """Open the UV Editor on the selected meshes"""
    bl_idname = "source2.uv_editor"
    bl_label = "UV Editor"

    def execute(self, context):
        return state.run(self, "UV Editor", lambda: textures.open_uv_editor(state.selected_meshes(context)
                                                                             or _check_meshes(context)) and None)


class SOURCE2_OT_uv_snapshot(bpy.types.Operator):
    """Save the UV layout as a PNG to paint over (one per material)"""
    bl_idname = "source2.uv_snapshot"
    bl_label = "UV snapshot"

    size: bpy.props.IntProperty(name="Size", default=2048, min=256, max=8192)

    def execute(self, context):
        def go():
            meshes = state.selected_meshes(context) or _check_meshes(context)
            out = os.path.join(state.workspace_dir(), "uv_snapshots")
            os.makedirs(out, exist_ok=True)
            written = []
            for row in textures.list_materials(meshes):
                written.append(textures.uv_snapshot(row, out, size=self.size))
            if not written:
                raise state.UserError("The selected meshes have no materials / UVs.")
            if not bpy.app.background:
                os.startfile(out)  # noqa: S606
            return "Saved %d UV snapshot(s) to %s" % (len(written), out)
        return state.run(self, "UV snapshot", go)


class SOURCE2_OT_checker(bpy.types.Operator):
    """Show a checker pattern on the model so stretched UVs stand out (click again to turn it off)"""
    bl_idname = "source2.checker"
    bl_label = "Checker preview"

    def execute(self, context):
        def go():
            meshes = _check_meshes(context)
            mats = [r.material for r in textures.list_materials(meshes)]
            if textures.checker_active(mats):
                textures.checker_off(mats)
                return "Checker off"
            textures.checker_on(mats)
            return "Checker on"
        return state.run(self, "Checker", go)


class SOURCE2_OT_shader_preview(bpy.types.Operator):
    """Render the current pose from this view using an approximation of Deadlock's hero material"""
    bl_idname = "source2.shader_preview"
    bl_label = "Preview Deadlock shaders"

    @classmethod
    def poll(cls, context):
        return context.area and context.area.type == "VIEW_3D"

    def execute(self, context):
        def go():
            meshes = state.selected_meshes(context) or _check_meshes(context)
            rotation = context.space_data.region_3d.view_rotation.copy()
            with state.progress("Deadlock shader preview"):
                image, notes = shader_preview.render(context, meshes, rotation)
            context.area.type = "IMAGE_EDITOR"
            context.area.spaces.active.image = image
            for note in notes:
                self.report({"WARNING"}, note)
            return "Deadlock shader preview • Shift+F5 returns to the 3D View"
        return state.run(self, "Shader preview", go)


CLASSES = (SOURCE2_OT_shader_preview, SOURCE2_OT_validate, SOURCE2_OT_check_uvs, SOURCE2_OT_select_issue, SOURCE2_OT_hero_textures,
           SOURCE2_OT_uv_editor, SOURCE2_OT_uv_snapshot, SOURCE2_OT_checker)
