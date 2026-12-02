"""Operators: fit the hero skeleton into the model, bind, the hero's proportions, weapon, weight tools."""
from __future__ import annotations

import bpy
from bpy.props import EnumProperty

from ..bl import display, groups, hero_workflow as hw, physics, skeleton_fit as sf, skin_tools
from . import state


def _object_mode():
    if bpy.context.mode != "OBJECT" and bpy.context.active_object is not None:
        bpy.ops.object.mode_set(mode="OBJECT")


def _weight_mesh(context):
    """The mesh weight tools work on: the active mesh (in edit / weight paint mode, its selected vertices)."""
    obj = context.active_object
    if obj is None or obj.type != "MESH":
        raise state.UserError("Select a bound mesh of your model.")
    if groups.mesh_armature(obj) is None:
        raise state.UserError("%s isn't bound yet: press BIND first." % obj.name)
    return obj


# --------------------------------------------------------------------------- fit
class SOURCE2_OT_fit(bpy.types.Operator):
    """Place a copy of the hero's skeleton inside your model: hips in the hips, elbows in the elbows..."""
    bl_idname = "source2.fit"
    bl_label = "Fit skeleton"

    def execute(self, context):
        p = context.scene.source2

        def go():
            _object_mode()
            hero = state.hero()
            fit_arm = sf.find_fit(hero)
            if fit_arm is None:
                fit_arm = sf.create_fit_skeleton(hero)["armature"]
            cust = state.custom(False)
            msg = "Fit skeleton created."
            if cust is not None:
                carm = groups.armature_of(cust)
                if carm is not None:
                    bm = hw.bone_map_for(cust, hero, state.DEFAULT_MAP)
                    r = sf.auto_fit(fit_arm, carm, bm, scale_model=cust if p.fit_scale else None)
                    msg = "Fitted: %d bones placed on your model, %d placed around them (model scale x%.3f)" % (
                        r["mapped"], r["unmapped"], r.get("scale") or 1.0)
                    if p.keep_physics:
                        ph = hw.add_physics(cust, hero, fit_arm, log=state.log_to(self))
                        if ph["chains"]:
                            msg += ", %d hair / cloth chains kept" % len(ph["chains"])
                else:
                    msg = "Your model has no skeleton: place the joints by hand (SNAP)."
            else:
                msg += " Import your model and press FIT again."
            try:
                sf.toggle_fit_mode(fit_arm, True, hero)
            except Exception:  # noqa: BLE001
                pass
            for o in context.selected_objects:
                o.select_set(False)
            fit_arm.select_set(True)
            context.view_layer.objects.active = fit_arm
            return msg
        return state.run(self, "Fit", go)


class SOURCE2_OT_snap(bpy.types.Operator):
    """Move the active fit bone to the middle of the selected vertices (select vertices in edit mode first)"""
    bl_idname = "source2.snap"
    bl_label = "Snap bone"

    def execute(self, context):
        def go():
            fit_arm = state.fit()
            bone = fit_arm.data.bones.active
            if bone is None:
                raise state.UserError("Make the bone to move active on the fit skeleton first.")
            meshes = [o for o in context.objects_in_mode if o.type == "MESH"] or state.selected_meshes(context)
            _object_mode()
            c = sf.snap_joint_to_selection(fit_arm, bone.name, meshes or None)
            return "%s moved to %s" % (bone.name, tuple(round(v, 3) for v in c))
        return state.run(self, "Snap", go)


class SOURCE2_OT_mirror_fit(bpy.types.Operator):
    """Copy the fitted joints of one side to the other"""
    bl_idname = "source2.mirror_fit"
    bl_label = "Mirror fit"

    side: EnumProperty(items=(("L->R", "Left to right", ""), ("R->L", "Right to left", "")))

    def execute(self, context):
        def go():
            _object_mode()
            n = sf.mirror_fit(state.fit(), self.side)
            return "Mirrored %s bones %s" % (n if isinstance(n, int) else "", self.side)
        return state.run(self, "Mirror", go)


class SOURCE2_OT_reset_bone(bpy.types.Operator):
    """Put the active fit bone back where FIT placed it (all bones when none is active)"""
    bl_idname = "source2.reset_bone"
    bl_label = "Reset bone"

    all_bones: bpy.props.BoolProperty(name="All bones", default=False)

    def execute(self, context):
        def go():
            fit_arm = state.fit()
            _object_mode()
            if self.all_bones or fit_arm.data.bones.active is None:
                sf.reset_all(fit_arm)
                return "Every fit bone reset to the hero's skeleton"
            name = fit_arm.data.bones.active.name
            sf.reset_joint(fit_arm, name)
            return "%s reset" % name
        return state.run(self, "Reset", go)


class SOURCE2_OT_xray(bpy.types.Operator):
    """See the skeleton through the model"""
    bl_idname = "source2.xray"
    bl_label = "X-ray bones"

    def execute(self, context):
        def go():
            arm = state.fit(False)
            if arm is None:
                h = state.hero()
                arm = groups.armature_of(h)
            arm.show_in_front = not arm.show_in_front
            return "Bones %s" % ("in front" if arm.show_in_front else "normal")
        return state.run(self, "X-ray", go)


class SOURCE2_OT_helpers(bpy.types.Operator):
    """Hide the extra helper bones so you only see the main ones"""
    bl_idname = "source2.helpers"
    bl_label = "Helper bones"

    def execute(self, context):
        def go():
            r = display.toggle_helper_bones(state.fit())
            return "%d helper bones %s" % (r["count"], "hidden" if r["hidden"] else "shown")
        return state.run(self, "Helper bones", go)


# --------------------------------------------------------------------------- bind
class SOURCE2_OT_bind(bpy.types.Operator):
    """Attach your model to the fitted skeleton (and give it the hero's bone lengths)"""
    bl_idname = "source2.bind"
    bl_label = "Bind"

    def execute(self, context):
        p = context.scene.source2

        def go():
            _object_mode()
            hero = state.hero()
            fit_arm = state.fit()
            cust = state.custom(False)
            if cust is None:
                sel = state.selected_meshes(context)
                if not sel:
                    raise state.UserError("Import a model first, or select the meshes to bind.")
                cust = hw.adopt_meshes(sel)["group"]
                groups.copy_hero_info(hero, cust)
            meshes = groups.meshes_of(cust)
            bm = hw.bone_map_for(cust, hero, state.DEFAULT_MAP)
            if p.loose_hands:
                bm = hw.without_fingers(bm)
            with state.progress("Bind"):
                res = sf.bind_to_fit(meshes, fit_arm, p.bind_method, bm, hero)
            if not res["meshes"]:
                raise state.UserError("Nothing was bound.")
            name = cust.name[:-len("_custom")] if cust.name.endswith("_custom") else cust.name
            col = hw._finish_swap(res["meshes"], hw.hero_info(hero), cust, hero, p.mod_name or name or None, True,
                                  state.log_to(self))
            msg = "Bound %d mesh(es) (%s)" % (len(res["meshes"]), res["method"])
            if p.smooth_cloth and physics.extra_bones(fit_arm):
                physics.smooth_weights(fit_arm, groups.meshes_of(col), iterations=p.smooth_cloth)
            if p.match_proportions:
                moved = sf.match_hero_proportions(groups.meshes_of(col), fit_arm)
                msg += ", %d bones set to the hero's lengths" % moved
            if not p.mod_name:
                p.mod_name = groups.get_str(col, hw.ATTR_MOD)
            return msg
        return state.run(self, "Bind", go)


class SOURCE2_OT_match_proportions(bpy.types.Operator):
    """Give the bound model the hero's bone lengths so its parts stay joined in game"""
    bl_idname = "source2.match_proportions"
    bl_label = "Match hero proportions"

    def execute(self, context):
        def go():
            _object_mode()
            moved = sf.match_hero_proportions(groups.meshes_of(state.swap()), state.fit())
            return "Model matched to the hero's bone lengths (%d bones)" % moved
        return state.run(self, "Match proportions", go)


class SOURCE2_OT_weapon(bpy.types.Operator):
    """Use the selected meshes as the hero's weapon: held where the hero holds theirs"""
    bl_idname = "source2.weapon"
    bl_label = "Use selected as weapon"

    def execute(self, context):
        def go():
            sel = state.selected_meshes(context)
            if not sel:
                raise state.UserError("Select your model's weapon meshes (after BIND).")
            _object_mode()
            sf.attach_as_weapon(sel, state.fit())
            return "%d mesh(es) now replace the hero's weapon" % len(sel)
        return state.run(self, "Weapon", go)


class SOURCE2_OT_rebind(bpy.types.Operator):
    """Make the current pose the new bind pose, keeping the weights"""
    bl_idname = "source2.rebind"
    bl_label = "Rebind"

    def execute(self, context):
        def go():
            _object_mode()
            sf.rebind_keep_weights(state.fit())
            return "Rebound, weights kept"
        return state.run(self, "Rebind", go)


# --------------------------------------------------------------------------- weight tools
class SOURCE2_OT_paint(bpy.types.Operator):
    """Paint weights on the active mesh"""
    bl_idname = "source2.paint"
    bl_label = "Paint"

    def execute(self, context):
        return state.run(self, "Paint", lambda: skin_tools.open_paint_weights(_weight_mesh(context)) and None)


WEIGHT_TOOLS = (("mirror", "Mirror", "Mirror weights from one side to the other"),
                ("smooth", "Smooth", "Smooth the weights of the selected vertices"),
                ("prune", "Prune", "Remove tiny weights (max 4 bones per vertex)"),
                ("hammer", "Hammer", "Fix odd vertices using their neighbours"),
                ("copy", "Copy", "Copy the weights of the selected vertices"),
                ("paste", "Paste", "Paste the copied weights onto the selected vertices"))


class SOURCE2_OT_weight_tool(bpy.types.Operator):
    """Weight tools on the active mesh (selected vertices in edit / weight paint mode, else all)"""
    bl_idname = "source2.weight_tool"
    bl_label = "Weight tool"

    tool: EnumProperty(items=WEIGHT_TOOLS)

    @classmethod
    def description(cls, context, props):
        return {k: d for k, _n, d in WEIGHT_TOOLS}.get(props.tool, "")

    def execute(self, context):
        p = context.scene.source2

        def go():
            obj = _weight_mesh(context)
            mode = obj.mode
            if mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            try:
                ids = None
                if self.tool in ("smooth", "hammer", "copy", "paste"):
                    ids = [v.index for v in obj.data.vertices if v.select]
                    if not ids and self.tool in ("copy", "paste"):
                        raise state.UserError("Select vertices first (edit mode).")
                    ids = ids or None
                if self.tool == "mirror":
                    skin_tools.mirror_weights(obj, p.mirror_dir)
                    out = "Weights mirrored %s" % p.mirror_dir
                elif self.tool == "smooth":
                    skin_tools.smooth_weights(obj, ids, strength=p.smooth_strength)
                    out = "Weights smoothed"
                elif self.tool == "prune":
                    r = skin_tools.prune_small_weights(obj, p.prune_threshold)
                    out = "Pruned: %s" % (r if not isinstance(r, dict) else "%d vertices changed" % r.get("changed", 0))
                elif self.tool == "hammer":
                    skin_tools.hammer_weights(obj, ids)
                    out = "Weights hammered"
                elif self.tool == "copy":
                    w = skin_tools.copy_vertex_weights(obj, ids)
                    out = "Copied weights of %d bones" % len(w)
                else:
                    try:
                        n = skin_tools.paste_vertex_weights(obj, ids)
                    except ValueError as e:
                        raise state.UserError(str(e))
                    out = "Pasted onto %d vertices" % n
            finally:
                if mode != "OBJECT":
                    bpy.ops.object.mode_set(mode=mode)
            return out
        return state.run(self, "Weights", go)


CLASSES = (SOURCE2_OT_fit, SOURCE2_OT_snap, SOURCE2_OT_mirror_fit, SOURCE2_OT_reset_bone, SOURCE2_OT_xray,
           SOURCE2_OT_helpers, SOURCE2_OT_bind, SOURCE2_OT_match_proportions, SOURCE2_OT_weapon, SOURCE2_OT_rebind,
           SOURCE2_OT_paint, SOURCE2_OT_weight_tool)
