"""Operators: preview the hero's real animations on the fit skeleton (or the hero), bind pose."""
from __future__ import annotations

import bpy
from bpy_extras.io_utils import ImportHelper

from ..bl import anim, groups
from ..core.pipeline.anim_export import ToolError, UnplayableClip
from ..core.pipeline.clips import ClipError
from . import state


def target_armature():
    """The armature clips play on: the fit skeleton (the swap meshes follow it), else the hero."""
    arm = state.fit(False)
    if arm is None:
        h = state.hero(False)
        arm = groups.armature_of(h) if h is not None else None
    if arm is None:
        raise state.UserError("Import a hero first.")
    return arm


class SOURCE2_OT_refresh_clips(bpy.types.Operator):
    """List every animation the hero has in the game"""
    bl_idname = "source2.refresh_clips"
    bl_label = "List animations"

    def execute(self, context):
        p = context.scene.source2

        def go():
            arm = target_armature()
            code, ws = anim.codename_of(arm), anim.workspace_of(arm)
            clips = anim.list_clips(code, ws)
            hidden = 0
            if clips and not anim.clips_probed(code, ws):
                try:
                    with state.progress("Animations") as pr:
                        hidden = len(anim.probe_clips(code, ws, progress=pr))
                    clips = anim.list_clips(code, ws)
                except ToolError as e:
                    print("[Source2] could not check which clips play: %s" % e)
            p.clips.clear()
            for c in clips:
                p.clips.add().clip = c.name
            if not clips:
                raise state.UserError("No animations found for %s (is the Deadlock folder set?)." % code)
            return "%d animations%s" % (len(clips), " (%d that can't play hidden)" % hidden if hidden else "")
        return state.run(self, "Animations", go)


class SOURCE2_OT_play_clip(bpy.types.Operator):
    """Load the selected animation onto the skeleton and play it"""
    bl_idname = "source2.play_clip"
    bl_label = "Load & play"

    play: bpy.props.BoolProperty(default=True)

    def execute(self, context):
        p = context.scene.source2

        def go():
            if not (0 <= p.clip_index < len(p.clips)):
                raise state.UserError("Pick an animation in the list.")
            name = p.clips[p.clip_index].clip
            arm = target_armature()
            try:
                with state.progress("Animation") as pr:
                    _anim, stats = anim.load_and_apply(arm, name, mode=p.anim_mode, codename=anim.codename_of(arm),
                                                       workspace=anim.workspace_of(arm), progress=pr)
            except UnplayableClip as e:
                p.clips.remove(p.clip_index)
                p.clip_index = min(p.clip_index, len(p.clips) - 1)
                raise state.UserError("%s Removed it from the list." % str(e).splitlines()[0])
            context.scene.frame_set(context.scene.frame_start)
            if self.play and not bpy.app.background and not context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
            skipped = stats.get("skipped") or []
            return "%s: %d frames on %d bones%s" % (name, stats.get("frames", 0), stats.get("animated", 0),
                                                    (", %d clip bones not in the skeleton" % len(skipped))
                                                    if skipped else "")
        return state.run(self, "Play animation", go)


class SOURCE2_OT_bind_pose(bpy.types.Operator):
    """Stop the animation and put the skeleton back in its starting (bind) pose"""
    bl_idname = "source2.bind_pose"
    bl_label = "Bind pose"

    def execute(self, context):
        def go():
            if context.screen is not None and context.screen.is_animation_playing:
                bpy.ops.screen.animation_cancel(restore_frame=True)
            n = 0
            for _label, arm, _kind in anim.find_skeletons():
                anim.go_to_bind(arm)
                n += 1
            return "%d skeleton(s) back in the bind pose" % n
        return state.run(self, "Bind pose", go)


class SOURCE2_OT_replace_clip(bpy.types.Operator):
    """Put the skeleton's current animation in the mod in place of the animation picked in the list. Load the
    game's own first, change it, then click this. Click again to leave the game's animation alone"""
    bl_idname = "source2.replace_clip"
    bl_label = "Replace in game"
    bl_options = {"UNDO"}

    def execute(self, context):
        p = context.scene.source2

        def go():
            arm = target_armature()
            ad = arm.animation_data
            act = ad.action if ad is not None else None
            if act is None:
                raise state.UserError("Load the animation and change it first.")
            if act.get(anim.PROP_REPLACES):
                name = act[anim.PROP_REPLACES]
                anim.set_replacement(arm, None)
                return "%s stays the game's own" % name
            if not (0 <= p.clip_index < len(p.clips)):
                raise state.UserError("Pick the animation to replace in the list.")
            name = p.clips[p.clip_index].clip
            if name.startswith("dmx/"):
                raise state.UserError("%s is not a gameplay animation: it can't be replaced." % name[4:])
            try:
                played = anim.check_replaceable(arm, name)
            except ClipError as e:
                raise state.UserError(str(e).splitlines()[0])
            anim.set_replacement(arm, name, own_length=p.own_length)
            msg = "Build will replace %s" % name
            if act.get(anim.PROP_MODE) == "rotation":
                msg += " (rotations only: use Game-accurate to move the body too)"
            if not played:
                msg += ". No animation graph of the game plays it: you may not see it in a match"
            return msg
        return state.run(self, "Replace animation", go)


class SOURCE2_OT_own_animation(bpy.types.Operator, ImportHelper):
    """Use an animation made for your model (FBX, glTF or .blend with the model's skeleton) in place of the one
    picked in the list"""
    bl_idname = "source2.own_animation"
    bl_label = "Use my animation"

    filter_glob: bpy.props.StringProperty(default="*.fbx;*.glb;*.gltf;*.blend", options={"HIDDEN"})
    speed: bpy.props.FloatProperty(name="Speed", default=1.0, min=0.1, max=10.0,
                                   description="Play it faster, for animations the game slows down")

    yaw: bpy.props.FloatProperty(name="Turn", default=0.0, min=-180.0, max=180.0,
                                 description="Degrees to turn it to the left (negative: right), for menus that "
                                             "don't look at the hero from the front")
    loop: bpy.props.BoolProperty(name="Loop smoothly", default=False,
                                 description="Blend the end into the start, for animations that repeat")

    def execute(self, context):
        p = context.scene.source2

        def go():
            if not (0 <= p.clip_index < len(p.clips)):
                raise state.UserError("Pick the animation to replace in the list first.")
            name = p.clips[p.clip_index].clip
            fit, cust = state.fit(), state.custom()
            try:
                anim.check_replaceable(fit, name)
                with state.progress("Animation"):
                    a = anim.load_own_animation(self.filepath, cust, state.hero(), fit, name, speed=self.speed,
                                                loop=self.loop,
                                                yaw=self.yaw)
            except (ClipError, ValueError) as e:
                raise state.UserError(str(e).splitlines()[0])
            anim.apply_animation(a, fit, mode="game")
            anim.set_replacement(fit, name, own_length=p.own_length)
            return "Build will replace %s with it (%d frames)" % (name, len(a.frames))
        return state.run(self, "Animation", go)


CLASSES = (SOURCE2_OT_own_animation, SOURCE2_OT_replace_clip, SOURCE2_OT_refresh_clips, SOURCE2_OT_play_clip, SOURCE2_OT_bind_pose)
