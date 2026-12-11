"""Operators: physics bones (hair / cloth / jiggle chains on the fit skeleton)."""
from __future__ import annotations

import os

import bpy

from ..bl import groups, hero_workflow as hw, physics
from ..core import physics as P
from . import state


def _selected_bones(context):
    """(fit armature, names of its selected bones; the active bone when nothing is selected)."""
    arm = state.fit()
    names = []
    if context.active_object is arm:
        if arm.mode == "POSE":
            names = [pb.name for pb in (context.selected_pose_bones or []) if pb.id_data is arm]
        elif arm.mode == "EDIT":
            names = [eb.name for eb in arm.data.edit_bones if eb.select]
        if not names and arm.data.bones.active is not None:
            names = [arm.data.bones.active.name]
    if not names:
        raise state.UserError("Select bones of the fit skeleton (Pose mode).")
    return arm, names


def _object_mode():
    if bpy.context.mode != "OBJECT" and bpy.context.active_object is not None:
        bpy.ops.object.mode_set(mode="OBJECT")


class SOURCE2_OT_physics_detect(bpy.types.Operator):
    """Find your model's own hair, skirt, coat and jiggle bones again and add them to the fit skeleton.
    Replaces the chains found before; press BIND afterwards"""
    bl_idname = "source2.physics_detect"
    bl_label = "Find the model's physics bones"

    def execute(self, context):
        def go():
            _object_mode()
            ph = hw.add_physics(state.custom(), state.hero(), state.fit(), log=state.log_to(self))
            if not ph["chains"]:
                return "No hair / cloth bones found in the model."
            return "%d chains kept (%d bones). Press BIND to keep their weights." % (len(ph["chains"]), ph["bones"])
        return state.run(self, "Physics", go)


class SOURCE2_OT_physics_add(bpy.types.Operator):
    """Add a new chain of physics bones under the active bone, for models without hair / cloth bones.
    Paint weights onto the new bones afterwards"""
    bl_idname = "source2.physics_add"
    bl_label = "Add a chain"

    def execute(self, context):
        p = context.scene.source2

        def go():
            arm, names = _selected_bones(context)
            _object_mode()
            sw = state.swap(False)
            meshes = groups.meshes_of(sw) if sw is not None else []
            tip = arm.matrix_world.inverted() @ context.scene.cursor.location if p.phys_to_cursor else None
            length = p.phys_length / p.phys_count if p.phys_length > 0.0 else None
            made = physics.add_chain(arm, names[0], p.phys_count, p.phys_kind, meshes=meshes, length=length, tip=tip)
            total = (arm.data.bones[made[-1]].head_local - arm.data.bones[made[0]].head_local).length
            return "Added %d bones (%.2f m) under %s: paint weights onto them." % (len(made) - 1, total, names[0])
        return state.run(self, "Physics", go)


class SOURCE2_OT_physics_tag(bpy.types.Operator):
    """Simulate the selected added bones as one chain of the chosen kind"""
    bl_idname = "source2.physics_tag"
    bl_label = "Simulate selected"

    def execute(self, context):
        p = context.scene.source2

        def go():
            arm, names = _selected_bones(context)
            try:
                root = physics.tag_chain(arm, names, p.phys_kind)
            except physics.PhysicsError as e:
                raise state.UserError(str(e))
            return "%s is now a %s chain." % (root, p.phys_kind)
        return state.run(self, "Physics", go)


class SOURCE2_OT_physics_rigid(bpy.types.Operator):
    """Stop simulating the selected bones: they stay, but move rigidly with the bone they hang from"""
    bl_idname = "source2.physics_rigid"
    bl_label = "Make rigid"

    def execute(self, context):
        def go():
            arm, names = _selected_bones(context)
            return "%d bones made rigid." % physics.untag(arm, names)
        return state.run(self, "Physics", go)


class SOURCE2_OT_physics_remove(bpy.types.Operator):
    """Delete the chains of the selected bones; their weights go back to the bone they hung from"""
    bl_idname = "source2.physics_remove"
    bl_label = "Remove chains"

    def execute(self, context):
        def go():
            arm, names = _selected_bones(context)
            chains = {arm.data.bones[n].get(physics.PROP_CHAIN) for n in names if n in arm.data.bones}
            chains.discard(None)
            if not chains:
                raise state.UserError("The selected bones are not physics bones.")
            _object_mode()
            return "%d bones removed." % physics.remove_chains(arm, chains)
        return state.run(self, "Physics", go)


class SOURCE2_OT_physics_smooth(bpy.types.Operator):
    """Blend the weights of the selected physics bones (all skirts, coats and sleeves when none is selected)
    with their neighbours, so the cloth bends as one surface"""
    bl_idname = "source2.physics_smooth"
    bl_label = "Smooth cloth weights"

    def execute(self, context):
        def go():
            arm = state.fit()
            names = None
            if context.active_object is arm and arm.mode == "POSE":
                names = [pb.name for pb in (context.selected_pose_bones or [])
                         if pb.bone.get(physics.PROP_CHAIN)] or None
            _object_mode()
            n = physics.smooth_weights(arm, groups.meshes_of(state.swap()), bones=names, iterations=1)
            return "Smoothed the weights of %d vertices." % n
        return state.run(self, "Physics", go)


class SOURCE2_OT_hide_part(bpy.types.Operator):
    """Delete the faces skinned to the selected bones and the bones below them: a hand hidden in a long
    sleeve, a body part covered by clothing"""
    bl_idname = "source2.hide_part"
    bl_label = "Delete the selected bones' faces"
    bl_options = {"UNDO"}

    def execute(self, context):
        def go():
            from ..bl import skin_tools
            arm, names = _selected_bones(context)
            _object_mode()
            n = skin_tools.delete_bone_faces(groups.meshes_of(state.swap()), arm, names)
            return "%d faces deleted." % n
        return state.run(self, "Hide part", go)


class SOURCE2_OT_cloth_proxy(bpy.types.Operator):
    """Use the selected mesh as the cloth: a simple sheet that is simulated in place of the skirt or coat it
    covers. It takes the model's weights if it has none. Run it again to make it a normal mesh"""
    bl_idname = "source2.cloth_proxy"
    bl_label = "Use selected as cloth sheet"
    bl_options = {"UNDO"}

    def execute(self, context):
        def go():
            sel = state.selected_meshes(context)
            sw = state.swap()
            mine = hw.swap_meshes(sw)
            if not sel:
                raise state.UserError("Select the mesh to simulate (after BIND).")
            if all(m in mine for m in sel) and len(sel) == len(mine):
                raise state.UserError("That's your whole model: select only the simple cloth mesh.")
            _object_mode()
            off = all(physics.is_proxy(m) for m in sel)
            for m in sel:
                try:
                    physics.set_proxy(m, not off, mine)
                except physics.PhysicsError as e:
                    raise state.UserError(str(e))
                groups.link(m, sw)
            return "%d mesh(es) %s" % (len(sel), "are normal meshes again" if off else "now simulate the cloth")
        return state.run(self, "Cloth", go)


class SOURCE2_OT_physics_preview(bpy.types.Operator):
    """Move the hair and cloth the way Deadlock will, over the animation on your model. Load an animation first;
    click again after changing a physics setting. Skirts and coats are shown as separate chains"""
    bl_idname = "source2.physics_preview"
    bl_label = "Preview physics"
    bl_options = {"UNDO"}

    def execute(self, context):
        p = context.scene.source2

        def go():
            from ..bl import cloth_preview
            from ..core.pipeline import vmdl
            arm = state.fit()
            _object_mode()
            info = hw.hero_info(groups.group_of(arm)) or hw.hero_info(state.hero(False))
            path = info.get("vmdl", "")
            sw = state.swap(False)
            try:
                with state.progress("Physics") as pr:
                    bones, frames = cloth_preview.bake(
                        arm, hw.swap_meshes(sw) if sw is not None else (),
                        vmdl.load(path) if os.path.isfile(path) else None,
                        {k: p.phys_stiffness for k in P.KINDS}, p.cloth_collision, p.wide_chains,
                        P.JIGGLE_KINDS if p.jiggle_mode == "jiggle" else (), p.preview_speed, pr,
                        state.physics_feel(p), p.body_collision, p.wind > 0.0)
            except ValueError as e:
                raise state.UserError(str(e))
            if not bpy.app.background and not context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
            return "Physics on %d bones, %d frames" % (bones, frames)
        return state.run(self, "Physics preview", go)


CLASSES = (SOURCE2_OT_physics_preview, SOURCE2_OT_cloth_proxy, SOURCE2_OT_physics_smooth, SOURCE2_OT_hide_part, SOURCE2_OT_physics_detect, SOURCE2_OT_physics_add, SOURCE2_OT_physics_tag, SOURCE2_OT_physics_rigid,
           SOURCE2_OT_physics_remove)
