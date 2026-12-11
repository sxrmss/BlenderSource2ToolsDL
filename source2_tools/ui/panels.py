"""Sidebar tab (3D View > N > Source2), in workflow order, plus a Source2 section in the Material properties."""
from __future__ import annotations

import bpy

from ..bl import anim, groups, physics
from ..core import __version__
from . import state, update

CATEGORY = "Source2"


def _p(context):
    return context.scene.source2


class _Panel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = CATEGORY


# --------------------------------------------------------------------------- lists
class SOURCE2_UL_heroes(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index):
        layout.label(text=item.display, icon="ARMATURE_DATA")
        layout.label(text=item.code)

    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        text = _p(context).hero_filter.lower()
        flags = [self.bitflag_filter_item if (not text or text in it.display.lower() or text in it.code.lower())
                 else 0 for it in items]
        return flags, []


class SOURCE2_UL_clips(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index):
        layout.label(text=item.clip, icon="ACTION")

    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        words = _p(context).clip_filter.lower().split()
        flags = [self.bitflag_filter_item if all(w in it.clip.lower() for w in words) else 0 for it in items]
        return flags, []


class SOURCE2_UL_issues(bpy.types.UIList):
    ICONS = {"error": "CANCEL", "warn": "ERROR", "warning": "ERROR", "info": "INFO", "ok": "CHECKMARK"}

    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index):
        layout.label(text=item.message, icon=self.ICONS.get(item.severity.lower(), "DOT"))


class SOURCE2_UL_parts(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index):
        layout.prop(item, "replace", text="")
        layout.label(text=item.mesh)


class SOURCE2_MT_shown(bpy.types.Menu):
    bl_idname = "SOURCE2_MT_shown"
    bl_label = "When the selected meshes show"

    def draw(self, context):
        sel = state.selected_meshes(context)
        now = (sel[0].get(groups.PROP_SHOWN) or "").split("|") if sel else [""]
        col = self.layout
        col.operator("source2.part_shown", text="Always", icon="CHECKMARK" if len(now) < 2 else "BLANK1").choice = ""
        for group, choices in state.body_groups():
            col.separator()
            col.label(text="Only with %s:" % group)
            for c in choices:
                on = group == now[0] and c in now[1:]
                col.operator("source2.part_shown", text=c, icon="CHECKMARK" if on else "BLANK1").choice = group + "|" + c


class SOURCE2_UL_mods(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index):
        layout.label(text=item.pak, icon="PACKAGE" if item.mod else "LOCKED")
        layout.label(text=item.mod or "(not made with Source2 Tools)")


# --------------------------------------------------------------------------- panels
class SOURCE2_PT_main(_Panel, bpy.types.Panel):
    bl_label = "Source2 Tools %s" % __version__
    bl_idname = "SOURCE2_PT_main"

    def draw(self, context):
        col = self.layout.column(align=True)
        if update.STATE["release"]:
            box = col.box()
            box.label(text=update.STATE["message"], icon="IMPORT")
            row = box.row(align=True)
            row.operator("source2.update_install", icon="FILE_REFRESH")
            row.operator("source2.update_notes", text="", icon="URL")
            row.operator("source2.update_skip", text="", icon="X")
        elif update.STATE["message"]:
            col.label(text=update.STATE["message"], icon="INFO")
        hero = state.hero(False)
        cust, sw, fit = state.custom(False), state.swap(False), state.fit(False)
        steps = (("Hero", hero is not None), ("Model", cust is not None), ("Fit", fit is not None),
                 ("Bind", sw is not None))
        row = col.row(align=True)
        for label, done in steps:
            row.label(text=label, icon="CHECKBOX_HLT" if done else "CHECKBOX_DEHLT")


class SOURCE2_PT_settings(_Panel, bpy.types.Panel):
    bl_label = "Settings"
    bl_parent_id = "SOURCE2_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        p = _p(context)
        col = self.layout.column()
        for key in ("deadlock_root", "cs2_root", "source2viewer", "workspace"):
            col.prop(p, key)
        col.operator("source2.autodetect", icon="VIEWZOOM")
        col.separator()
        col.prop(p, "update_check")
        col.operator("source2.check_updates", icon="FILE_REFRESH")


class SOURCE2_PT_hero(_Panel, bpy.types.Panel):
    bl_label = "1. Hero"
    bl_parent_id = "SOURCE2_PT_main"

    def draw(self, context):
        p = _p(context)
        col = self.layout.column()
        row = col.row(align=True)
        row.prop(p, "hero_filter", text="", icon="VIEWZOOM")
        row.operator("source2.refresh_heroes", text="", icon="FILE_REFRESH")
        if len(p.heroes):
            col.template_list("SOURCE2_UL_heroes", "", p, "heroes", p, "hero_index", rows=5)
        else:
            col.label(text="Press refresh to list the heroes.", icon="INFO")
        row = col.row(align=True)
        row.scale_y = 1.3
        row.operator("source2.import_hero", icon="IMPORT")
        row.operator("source2.hero_textures", text="", icon="TEXTURE")


class SOURCE2_PT_model(_Panel, bpy.types.Panel):
    bl_label = "2. Your model"
    bl_parent_id = "SOURCE2_PT_main"

    def draw(self, context):
        p = _p(context)
        col = self.layout.column()
        col.prop(p, "import_fit")
        col.prop(p, "omit_outline")
        row = col.row()
        row.scale_y = 1.3
        row.operator("source2.import_model", icon="FILE_3D")
        col.operator("source2.use_selected", icon="RESTRICT_SELECT_OFF")
        cust = state.custom(False)
        if cust is not None:
            col.label(text="%s: %d mesh(es)" % (cust.name, len(groups.meshes_of(cust))), icon="OBJECT_DATA")


class SOURCE2_PT_fit(_Panel, bpy.types.Panel):
    bl_label = "3. Fit the skeleton"
    bl_parent_id = "SOURCE2_PT_main"

    def draw(self, context):
        p = _p(context)
        col = self.layout.column()
        col.prop(p, "fit_scale")
        col.prop(p, "keep_physics")
        row = col.row()
        row.scale_y = 1.3
        row.operator("source2.fit", text="FIT", icon="ARMATURE_DATA")
        grid = col.grid_flow(columns=3, align=True)
        grid.operator("source2.snap", text="SNAP", icon="SNAP_ON")
        grid.operator("source2.mirror_fit", text="L > R").side = "L->R"
        grid.operator("source2.mirror_fit", text="R > L").side = "R->L"
        grid.operator("source2.reset_bone", text="RESET", icon="LOOP_BACK")
        grid.operator("source2.xray", text="XRAY", icon="XRAY")
        grid.operator("source2.helpers", text="HIDE", icon="HIDE_ON")
        col.label(text="Move bones, don't rename or delete them.", icon="INFO")


class SOURCE2_PT_physics(_Panel, bpy.types.Panel):
    bl_label = "Hair & cloth physics"
    bl_parent_id = "SOURCE2_PT_fit"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        p = _p(context)
        col = self.layout.column()
        arm = state.fit(False)
        if arm is not None:
            rows = physics.summary(arm)
            col.label(text="%d chains, %d bones" % (len(rows), sum(r[2] for r in rows)), icon="PHYSICS")
        col.operator("source2.physics_detect", icon="FILE_REFRESH")
        col.prop(p, "phys_kind")
        row = col.row(align=True)
        row.operator("source2.physics_tag", text="Simulate")
        row.operator("source2.physics_rigid", text="Rigid")
        row.operator("source2.physics_remove", text="", icon="TRASH")
        row = col.row(align=True)
        row.prop(p, "phys_count")
        sub = row.row(align=True)
        sub.active = not p.phys_to_cursor
        sub.prop(p, "phys_length")
        row = col.row(align=True)
        row.prop(p, "phys_to_cursor", toggle=True, icon="PIVOT_CURSOR")
        row.operator("source2.physics_add", text="Add chain", icon="ADD")
        row = col.row(align=True)
        row.prop(p, "smooth_cloth")
        row.operator("source2.physics_smooth", text="", icon="MOD_SMOOTH")
        col.prop(p, "phys_stiffness")
        for kind in sorted({r[1] for r in rows}) if arm is not None else ():
            col.label(text=physics.P.KIND_LABELS.get(kind, kind) + ":")
            row = col.row(align=True)
            for f in physics.P.FEELS:
                row.prop(p, "phys_%s_%s" % (f, kind), slider=True)
        row = col.row(align=True)
        row.operator("source2.physics_preview", icon="PLAY")
        row.prop(p, "preview_speed")
        col.prop(p, "cloth_sheets")
        col.operator("source2.cloth_proxy", icon="MOD_CLOTH")
        col.prop(p, "wide_chains")
        col.prop(p, "cloth_collision")
        col.prop(p, "body_collision")
        col.prop(p, "wind")
        col.prop(p, "jiggle_mode")


class SOURCE2_PT_weights(_Panel, bpy.types.Panel):
    bl_label = "4. Weights"
    bl_parent_id = "SOURCE2_PT_main"

    def draw(self, context):
        p = _p(context)
        col = self.layout.column()
        col.prop(p, "bind_method")
        col.prop(p, "match_proportions")
        col.prop(p, "loose_hands")
        row = col.row()
        row.scale_y = 1.3
        row.operator("source2.bind", text="BIND", icon="MOD_ARMATURE")
        col.operator("source2.weapon", icon="TOOL_SETTINGS")
        col.operator("source2.hide_part", icon="HIDE_ON")
        grid = col.grid_flow(columns=3, align=True)
        grid.operator("source2.rebind", text="REB")
        grid.operator("source2.paint", text="PAINT", icon="BRUSH_DATA")
        for tool, label in (("mirror", "MIR"), ("smooth", "SMTH"), ("prune", "PRUN"), ("hammer", "HAM"),
                            ("copy", "COPY"), ("paste", "PASTE")):
            grid.operator("source2.weight_tool", text=label).tool = tool
        sub = col.column(align=True)
        sub.prop(p, "mirror_dir")
        sub.prop(p, "prune_threshold")
        sub.prop(p, "smooth_strength")


class SOURCE2_PT_anim(_Panel, bpy.types.Panel):
    bl_label = "5. Animations"
    bl_parent_id = "SOURCE2_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        p = _p(context)
        col = self.layout.column()
        row = col.row(align=True)
        row.prop(p, "clip_filter", text="", icon="VIEWZOOM")
        row.operator("source2.refresh_clips", text="", icon="FILE_REFRESH")
        if len(p.clips):
            col.template_list("SOURCE2_UL_clips", "", p, "clips", p, "clip_index", rows=6)
        col.prop(p, "anim_mode", expand=True)
        row = col.row(align=True)
        row.scale_y = 1.3
        row.operator("source2.play_clip", icon="PLAY")
        row.operator("source2.bind_pose", text="POSE", icon="ARMATURE_DATA")
        col.operator("source2.replace_clip", icon="ACTION")
        col.operator("source2.own_animation", icon="FILE_FOLDER")
        col.prop(p, "own_length")
        for name in sorted(anim.replacements()):
            col.label(text="Replaces %s" % name, icon="CHECKMARK")


class SOURCE2_PT_check(_Panel, bpy.types.Panel):
    bl_label = "6. Check & UVs"
    bl_parent_id = "SOURCE2_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        p = _p(context)
        col = self.layout.column()
        row = col.row(align=True)
        row.scale_y = 1.3
        row.operator("source2.validate", text="VALID", icon="CHECKMARK")
        row.operator("source2.check_uvs", text="UV CHECK", icon="UV")
        if len(p.issues):
            col.template_list("SOURCE2_UL_issues", "", p, "issues", p, "issue_index", rows=5)
            col.operator("source2.select_issue", icon="RESTRICT_SELECT_OFF")
        grid = col.grid_flow(columns=3, align=True)
        grid.operator("source2.uv_editor", text="UV Editor")
        grid.operator("source2.uv_snapshot", text="Snapshot")
        grid.operator("source2.checker", text="Checker")
        col.operator("source2.shader_preview", icon="SHADING_RENDERED")


class SOURCE2_PT_build(_Panel, bpy.types.Panel):
    bl_label = "7. Build"
    bl_parent_id = "SOURCE2_PT_main"

    def draw(self, context):
        p = _p(context)
        col = self.layout.column()
        col.prop(p, "mod_name")
        row = col.row(align=True)
        row.label(text="Hero parts to replace:")
        row.operator("source2.refresh_build", text="", icon="FILE_REFRESH")
        if len(p.mesh_rows):
            col.template_list("SOURCE2_UL_parts", "", p, "mesh_rows", p, "part_index", rows=4)
        sel = state.selected_meshes(context)
        row = col.row(align=True)
        row.enabled = bool(sel)
        shown = (sel[0].get(groups.PROP_SHOWN) or "").split("|")[1:] if sel else []
        row.menu("SOURCE2_MT_shown", text="Selected shows: " + (", ".join(shown) if shown else "always"), icon="HIDE_OFF")
        col.prop(p, "keep_shape")
        col.prop(p, "install")
        col.prop(p, "export_dir")
        row = col.row()
        row.scale_y = 1.5
        row.operator("source2.build", text="BUILD", icon="EXPORT")
        log = context.window_manager.get("s2_log", "")
        if log:
            box = col.box()
            for line in log.splitlines()[-4:]:
                box.label(text=line[:80])


class SOURCE2_PT_mods(_Panel, bpy.types.Panel):
    bl_label = "Installed mods"
    bl_parent_id = "SOURCE2_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        p = _p(context)
        col = self.layout.column()
        row = col.row(align=True)
        row.operator("source2.refresh_mods", icon="FILE_REFRESH")
        row.operator("source2.uninstall_mod", text="", icon="TRASH")
        if len(p.mods):
            col.template_list("SOURCE2_UL_mods", "", p, "mods", p, "mod_index", rows=4)
        col.label(text="Other people's mods are never touched.", icon="LOCKED")


class SOURCE2_PT_material(bpy.types.Panel):
    bl_label = "Source2 (Deadlock look)"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        return context.material is not None

    def draw(self, context):
        mp = context.material.source2
        col = self.layout.column()
        col.prop(mp, "transparency")
        col.prop(mp, "double_sided")
        col.prop(mp, "roughness")
        col.prop(mp, "metalness")
        col.prop(mp, "outline_tint")
        col.prop(mp, "outline_strength")
        col.prop(mp, "rim_light")
        col.prop(mp, "self_illum")


CLASSES = (SOURCE2_MT_shown, SOURCE2_UL_heroes, SOURCE2_UL_clips, SOURCE2_UL_issues, SOURCE2_UL_parts, SOURCE2_UL_mods,
           SOURCE2_PT_main, SOURCE2_PT_settings, SOURCE2_PT_hero, SOURCE2_PT_model, SOURCE2_PT_fit, SOURCE2_PT_physics,
           SOURCE2_PT_weights, SOURCE2_PT_anim, SOURCE2_PT_check, SOURCE2_PT_build, SOURCE2_PT_mods,
           SOURCE2_PT_material)
