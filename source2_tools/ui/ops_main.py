"""Operators: settings, updates, hero / model import, build and installed mods."""
from __future__ import annotations

import os
import webbrowser

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..bl import groups, hero_workflow as hw
from ..core import physics
from ..core.pipeline import model_convert, package, paths
from . import state, update


def _props(context):
    return context.scene.source2


# --------------------------------------------------------------------------- settings / updates
class SOURCE2_OT_autodetect(bpy.types.Operator):
    """Find Deadlock, the CS2 Workshop Tools and Source2Viewer-CLI automatically"""
    bl_idname = "source2.autodetect"
    bl_label = "Auto-detect"

    def execute(self, context):
        def go():
            st = state.settings()
            for k in ("deadlock_root", "cs2_root", "source2viewer"):
                st.set(k, "")
            found = {"deadlock_root": st.deadlock_root(), "cs2_root": st.cs2_root(),
                     "source2viewer": st.source2viewer()}
            for k, v in found.items():
                st.set(k, v or "")
            st.save()
            missing = [k for k, v in found.items() if not v]
            return ("Found everything." if not missing else
                    "Not found: %s. Set it with the folder button." % ", ".join(missing))
        return state.run(self, "Auto-detect", go)


class SOURCE2_OT_check_updates(bpy.types.Operator):
    """Check GitHub for a newer version of Source2 Tools"""
    bl_idname = "source2.check_updates"
    bl_label = "Check for updates"

    def execute(self, context):
        update.check_async(manual=True)
        self.report({"INFO"}, "Checking for updates...")
        return {"FINISHED"}


class SOURCE2_OT_update_install(bpy.types.Operator):
    """Download and install the new version, then restart Blender"""
    bl_idname = "source2.update_install"
    bl_label = "Update now"

    def execute(self, context):
        rel = update.STATE["release"]
        if not rel:
            self.report({"WARNING"}, "No update found yet: check first.")
            return {"CANCELLED"}
        return state.run(self, "Update", lambda: "Updated to %s. Restart Blender to finish." % update.install(rel))


class SOURCE2_OT_update_skip(bpy.types.Operator):
    """Don't remind me about this version again"""
    bl_idname = "source2.update_skip"
    bl_label = "Skip this version"

    def execute(self, context):
        if update.STATE["release"]:
            update.skip(update.STATE["release"])
        return {"FINISHED"}


class SOURCE2_OT_update_notes(bpy.types.Operator):
    """Open the release page with what's new"""
    bl_idname = "source2.update_notes"
    bl_label = "What's new"

    def execute(self, context):
        rel = update.STATE["release"]
        if rel and rel.get("page"):
            webbrowser.open(rel["page"])
        return {"FINISHED"}


class SOURCE2_OT_update_prompt(bpy.types.Operator):
    """A new version of Source2 Tools is available"""
    bl_idname = "source2.update_prompt"
    bl_label = "Source2 Tools update"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420, confirm_text="Update now")

    def draw(self, context):
        rel = update.STATE["release"] or {}
        col = self.layout.column()
        col.label(text=update.STATE["message"] or "A new version is available.")
        notes = (rel.get("notes") or "").splitlines()
        for line in [n for n in notes if n.strip()][:8]:
            col.label(text=line[:90])
        row = col.row()
        row.operator("source2.update_notes", icon="URL")
        row.operator("source2.update_skip")

    def execute(self, context):
        return bpy.ops.source2.update_install()


# --------------------------------------------------------------------------- hero
class SOURCE2_OT_refresh_heroes(bpy.types.Operator):
    """Read the hero list from Deadlock"""
    bl_idname = "source2.refresh_heroes"
    bl_label = "Refresh heroes"

    def execute(self, context):
        def go():
            p = _props(context)
            rows = hw.list_available_heroes(state.workspace_dir())
            p.heroes.clear()
            for code, display in sorted(rows, key=lambda r: r[1].lower()):
                it = p.heroes.add()
                it.code, it.display = code, display
            if not rows:
                raise state.UserError("No heroes found: set the Deadlock folder in Settings.")
            return "%d heroes" % len(rows)
        return state.run(self, "Hero list", go)


class SOURCE2_OT_import_hero(bpy.types.Operator):
    """Import the hero: their skeleton and body (the first time takes a minute while it's extracted)"""
    bl_idname = "source2.import_hero"
    bl_label = "Import hero"

    code: StringProperty(name="Hero codename", default="")
    force: BoolProperty(name="Re-import", default=False)

    def execute(self, context):
        p = _props(context)
        code = self.code
        if not code and 0 <= p.hero_index < len(p.heroes):
            code = p.heroes[p.hero_index].code
        if not code:
            self.report({"WARNING"}, "Pick a hero in the list first.")
            return {"CANCELLED"}

        def go():
            with state.progress("Import hero") as pr:
                res = hw.import_hero(code, state.workspace_dir(), log=state.log_to(self), progress=pr,
                                     force=self.force)
            return "Imported %s (%d meshes)" % (res["group"].name, len(res["meshes"]))
        return state.run(self, "Import hero", go)


class SOURCE2_OT_import_model(bpy.types.Operator, ImportHelper):
    """Import your model and fit it to the hero (size, direction, position)"""
    bl_idname = "source2.import_model"
    bl_label = "Import model"

    filter_glob: StringProperty(default="*" + ";*".join(hw.SUPPORTED), options={"HIDDEN"})
    model: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        p = _props(context)

        def go():
            hero = state.hero()
            if self.filepath.lower().endswith(".vpk") and not self.model:
                models = model_convert.list_vpk_models(self.filepath)
                if not models:
                    raise state.UserError("%s holds no model (.vmdl_c)." % os.path.basename(self.filepath))
                if len(models) > 1:
                    bpy.ops.source2.import_vpk_model("INVOKE_DEFAULT", filepath=self.filepath)
                    return "Pick the model to import"
                self.model = models[0]
            with state.progress("Import model") as pr:
                res = hw.import_custom_model(self.filepath, hero, state.DEFAULT_MAP, fit=p.import_fit,
                                              log=state.log_to(self), progress=pr, omit_outline=p.omit_outline,
                                              model=self.model or None)
            if not p.mod_name:
                p.mod_name = os.path.splitext(os.path.basename(self.model or self.filepath))[0]
            return "Imported %s (%d meshes)" % (res["group"].name, len(res["meshes"]))
        return state.run(self, "Import model", go)


_VPK_ITEMS = []     # Blender needs the enum strings kept alive


def _vpk_models(self, context):
    _VPK_ITEMS[:] = [(m, m.rsplit("/", 1)[-1], m) for m in model_convert.list_vpk_models(self.filepath)]
    return _VPK_ITEMS


class SOURCE2_OT_import_vpk_model(bpy.types.Operator):
    """Pick which model of the mod (.vpk) to import"""
    bl_idname = "source2.import_vpk_model"
    bl_label = "Import model from mod"

    filepath: StringProperty(options={"HIDDEN"})
    model: EnumProperty(name="Model", items=_vpk_models)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def execute(self, context):
        return bpy.ops.source2.import_model("EXEC_DEFAULT", filepath=self.filepath, model=self.model)


class SOURCE2_OT_use_selected(bpy.types.Operator):
    """Use the selected meshes (already in this file) as your model"""
    bl_idname = "source2.use_selected"
    bl_label = "Use selected meshes as the model"

    def execute(self, context):
        def go():
            res = hw.adopt_meshes(state.selected_meshes(context))
            hero = state.hero(False)
            if hero is not None:
                groups.copy_hero_info(hero, res["group"])
            return "%d mesh(es) are now your model (%s)" % (len(res["meshes"]), res["group"].name)
        return state.run(self, "Use selected", go)


# --------------------------------------------------------------------------- build / mods
class SOURCE2_OT_refresh_build(bpy.types.Operator):
    """List the hero's parts you can replace"""
    bl_idname = "source2.refresh_build"
    bl_label = "Refresh parts"

    def execute(self, context):
        p = _props(context)

        def go():
            hero = state.hero()
            info = hw.hero_info(hero)
            rows = hw.list_hero_meshes(info["codename"], info["workspace"], hero, state.swap(False))
            p.mesh_rows.clear()
            for n, f, keep in rows:
                r = p.mesh_rows.add()
                r.mesh, r.file, r.replace = n, f, keep
            sw = state.swap(False)
            if sw is not None and not p.mod_name:
                p.mod_name = groups.get_str(sw, hw.ATTR_MOD)
            return "%d parts" % len(rows)
        return state.run(self, "Parts", go)


class SOURCE2_OT_part_shown(bpy.types.Operator):
    """When the game shows the selected meshes: the hero's abilities and animations switch between these parts"""
    bl_idname = "source2.part_shown"
    bl_label = "Shown"
    bl_options = {"UNDO"}

    choice: bpy.props.StringProperty(options={"HIDDEN"})

    def execute(self, context):
        def go():
            sel = state.selected_meshes(context)
            mine = hw.swap_meshes(state.swap())
            if not sel or any(m not in mine for m in sel):
                raise state.UserError("Select meshes of your model (after BIND).")
            group, _, c = self.choice.partition("|")
            for m in sel:
                was, *choices = (m.get(groups.PROP_SHOWN) or "").split("|")
                choices = choices if was == group else []
                choices = [x for x in choices if x != c] if c in choices else choices + [c]
                m[groups.PROP_SHOWN] = "|".join([group] + choices) if c and choices else ""
            return "%d mesh(es): %s" % (len(sel), sel[0][groups.PROP_SHOWN].replace("|", " / ") or "always shown")
        return state.run(self, "Parts", go)


class SOURCE2_OT_build(bpy.types.Operator):
    """Build the mod: textures, materials, model, compile, pack (and install into Deadlock)"""
    bl_idname = "source2.build"
    bl_label = "Build"

    def execute(self, context):
        p = _props(context)

        def go():
            sw = state.swap()
            if not p.mod_name.strip():
                raise state.UserError("Give your mod a name.")
            if not len(p.mesh_rows):
                bpy.ops.source2.refresh_build()
            repl = [r.mesh for r in p.mesh_rows if r.replace]
            log = state.log_to(self)
            with state.progress("Build") as pr:
                res = hw.build_mod(sw, p.mod_name.strip(), replace_meshes=repl or None, install=p.install, log=log,
                                   progress=pr, keep_shape=p.keep_shape, jiggle_mode=p.jiggle_mode,
                                   cloth_collision=p.cloth_collision, cloth_sheets=p.cloth_sheets,
                                   wide_chains=p.wide_chains, physics_feel=state.physics_feel(p),
                                   body_collision=p.body_collision, wind=p.wind,
                                   physics_stiffness={k: p.phys_stiffness for k in physics.KINDS},
                                   export_dir=bpy.path.abspath(p.export_dir) if p.export_dir.strip() else "")
            if not res.ok:
                raise RuntimeError(res.errors[0] if res.errors else "build failed")
            bpy.ops.source2.refresh_mods()
            for c in res.checks:
                self.report({"WARNING"}, c)
            msg = ("Built and installed: %s" % res.installed) if res.installed else ("Built: %s" % res.vpk)
            return msg + (", files saved to %s" % res.exported if res.exported else "") + (
                ". %d thing(s) to look at before you play" % len(res.checks) if res.checks else "")
        return state.run(self, "Build", go)


def _paks():
    st = state.settings()
    dl = st.deadlock_root()
    return st, dl


class SOURCE2_OT_refresh_mods(bpy.types.Operator):
    """List the mods installed in your Deadlock folder"""
    bl_idname = "source2.refresh_mods"
    bl_label = "Refresh mods"

    def execute(self, context):
        p = _props(context)

        def go():
            st, dl = _paks()
            p.mods.clear()
            if not dl:
                raise state.UserError("Deadlock folder not set (Settings).")
            addons = paths.deadlock_addons_dir(dl)
            for pak in package.installed_paks(dl):
                it = p.mods.add()
                it.pak, it.mod = pak, package.vpk_marker(os.path.join(addons, pak)) or ""
            return "%d installed mod(s)" % len(p.mods)
        return state.run(self, "Mods", go)


class SOURCE2_OT_uninstall_mod(bpy.types.Operator):
    """Remove the selected mod (only mods made with Source2 Tools)"""
    bl_idname = "source2.uninstall_mod"
    bl_label = "Remove mod"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        p = _props(context)

        def go():
            if not (0 <= p.mod_index < len(p.mods)):
                raise state.UserError("Pick a mod in the list.")
            it = p.mods[p.mod_index]
            if not it.mod:
                raise state.UserError("%s wasn't made with Source2 Tools, so it's left alone." % it.pak)
            st, dl = _paks()
            records = dict(st.get("installed_paks") or {})
            gone = package.uninstall(dl, it.pak, record=records.get(it.pak))
            if gone and it.pak in records:
                del records[it.pak]
                st.set("installed_paks", records)
                st.save()
            bpy.ops.source2.refresh_mods()
            return "Removed %s" % it.pak if gone else "Nothing removed"
        return state.run(self, "Remove mod", go)


class SOURCE2_OT_open_folder(bpy.types.Operator):
    """Open a folder in Explorer"""
    bl_idname = "source2.open_folder"
    bl_label = "Open folder"

    path: StringProperty()

    def execute(self, context):
        if self.path and os.path.isdir(self.path):
            os.startfile(self.path)  # noqa: S606 - Windows only add-on
            return {"FINISHED"}
        self.report({"WARNING"}, "Folder not found: %s" % self.path)
        return {"CANCELLED"}


CLASSES = (SOURCE2_OT_autodetect, SOURCE2_OT_check_updates, SOURCE2_OT_update_install, SOURCE2_OT_update_skip,
           SOURCE2_OT_update_notes, SOURCE2_OT_update_prompt, SOURCE2_OT_refresh_heroes, SOURCE2_OT_import_hero,
           SOURCE2_OT_import_model, SOURCE2_OT_import_vpk_model, SOURCE2_OT_use_selected, SOURCE2_OT_refresh_build, SOURCE2_OT_part_shown, SOURCE2_OT_build,
           SOURCE2_OT_refresh_mods, SOURCE2_OT_uninstall_mod, SOURCE2_OT_open_folder)
