"""Bake a hero animation clip (``formats.gltf.NamedAnimation``, Source space, LOCAL transforms) onto an armature.

    stats = apply_animation(anim, arm_obj, mode="game", strip_root_motion=False)
    clear_animation(arm_obj)         # remove the baked action and put every bone back at rest
    go_to_bind(arm_obj)              # same as clear_animation (bind pose = rest pose)

Why "game" mode exists: in Deadlock the joint positions at runtime come from the animation clips (translations AND
rotations), the model's bind pose only defines the vertex binding.  ``mode="game"`` therefore puts every bone frame
exactly at the clip's transform (the bones land at the hero's proportions, like in the game);
``mode="rotation"`` (alias ``"rotation_only"``) keeps each bone's own (e.g. fitted) LENGTH: rotations and bone
directions follow the clip, bones directly under the root are placed like the clip scaled to the skeleton's size,
the root stays at its rest position.  It shows the artist's fit.

Bones are matched by their Source name (``rig.s2_name``), so this works on the imported hero armature as well as on
a fitted ``<code>_fit`` armature with another rest pose: the clip's local transform is the bone's FRAME relative to
its parent's posed frame (see :mod:`rig`); per frame we compose the posed frames parents first and convert each one
to ``pose_bone.matrix_basis`` (quaternion rotation mode, so there is no Euler rotate order to care about).

Keys are written straight into a slotted (layered) Action through the channelbag F-Curve API with
``keyframe_points.add`` + ``foreach_set`` (linear interpolation); channels that never change are set as plain
values instead of being keyed, like the Maya version.
"""
from __future__ import annotations

import json
import math
import os
import re

import bpy
from mathutils import Matrix, Quaternion, Vector

from . import convert, groups, physics, rig
from ..core.physics import HAIR_SWING_RADIANS

PROP_ANIM = "s2_anim_name"       # on the armature object: name of the baked clip
PROP_REPLACES = "s2_replaces"    # on an action: name of the hero's clip it replaces in game
PROP_OWN_LENGTH = "s2_own_length"  # on an action that replaces a clip: 1 = with its own length
PROP_REST = "s2_replaces_rest"   # on an action that replaces a clip: the rest pose it was made on
PROP_MODE = "s2_anim_mode"       # on actions made here: the mode they were baked in
PROP_ACTION = "s2_anim_action"   # on actions made here (so re-baking replaces them)
MODES = ("game", "rotation", "rotation_only")
_EPS_T = 1e-7      # metres
_EPS_R = 1e-7      # quaternion components
_LINEAR = 1        # Keyframe.interpolation enum index of 'LINEAR'


# --------------------------------------------------------------------------- finding armatures / bones
def _ends_numbered(name, suffix):
    return re.search(re.escape(suffix) + r"(\d+|\.\d{3})$", name) is not None


def find_skeletons():
    """Armatures that can be animated: ``[(label, armature object, kind)]`` with kind ``hero`` / ``fit`` / ``swap``
    (group collections tagged ``s2_kind``, or collections / armatures named ``*_hero`` / ``*_fit`` / ``*_swap``),
    else every armature in the file as kind ``skeleton``."""
    found, seen = [], set()

    def add(label, arm, kind):
        if arm is not None and arm.type == "ARMATURE" and arm.name not in seen:
            seen.add(arm.name)
            found.append(("%s  (%s)" % (label, kind), arm, kind))

    for kind in ("hero", "fit", "swap"):
        for col in bpy.data.collections:
            if groups.kind_of(col) == kind:
                add(col.name, groups.armature_of(col), kind)
    for kind in ("hero", "fit", "swap"):
        for col in bpy.data.collections:
            if not groups.kind_of(col) and (col.name.endswith("_" + kind) or _ends_numbered(col.name, "_" + kind)):
                add(col.name, groups.armature_of(col), kind)
        for o in bpy.data.objects:
            if o.type == "ARMATURE" and (o.name.endswith("_" + kind) or _ends_numbered(o.name, "_" + kind)):
                add(o.name, o, kind)
    if not found:
        for o in bpy.data.objects:
            if o.type == "ARMATURE":
                add(o.name, o, "skeleton")
    return found


def bone_map(arm_obj):
    """``{lower-case Source name: Blender bone name}`` (Blender names are accepted too, Source names win)."""
    out = {}
    for b in arm_obj.data.bones:
        out.setdefault(rig.s2_name(b).lower(), b.name)
    for b in arm_obj.data.bones:
        out.setdefault(b.name.lower(), b.name)
    return out


def map_clip_bones(anim, arm_obj):
    """``({clip bone index: Blender bone name}, [clip bone names not found])`` for bones keyed in every frame."""
    bmap = bone_map(arm_obj)
    names = getattr(anim, "bones", None) or []
    out, skipped = {}, []
    for bi, nm in enumerate(names):
        b = bmap.get(nm.lower())
        if b is None:
            if anim.frames and bi in anim.frames[0].transforms:
                skipped.append(nm)
            continue
        if all(bi in fr.transforms for fr in anim.frames):
            out[bi] = b
    return out, skipped


# --------------------------------------------------------------------------- clear / bind / time range
def _remove_our_action(arm_obj):
    ad = arm_obj.animation_data
    if ad is None or ad.action is None:
        return
    act = ad.action
    ad.action = None
    if act.get(PROP_ACTION) and not act.get(PROP_REPLACES) and act.users == 0:
        bpy.data.actions.remove(act)


def clear_animation(arm_obj, restore_bind=True):
    """Remove the baked action of ``arm_obj`` and (``restore_bind``) put every pose bone back at rest.
    Returns the number of bones."""
    _remove_our_action(arm_obj)
    if restore_bind:
        for pb in arm_obj.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
    if PROP_ANIM in arm_obj:
        arm_obj[PROP_ANIM] = ""
    _update()
    return len(arm_obj.pose.bones)


def go_to_bind(arm_obj):
    """Bind (rest) pose: the baked animation is removed and every bone's basis reset."""
    return clear_animation(arm_obj, restore_bind=True)


def set_time_range(anim, start_frame=1, set_fps=True, scene=None):
    """Scene fps (``set_fps``) and frame range from ``anim``; jumps to ``start_frame``.  Returns (start, end)."""
    scene = scene or bpy.context.scene
    if set_fps and anim.fps and anim.fps > 0:
        fps = int(math.ceil(anim.fps - 1e-6))
        scene.render.fps = max(1, fps)
        scene.render.fps_base = scene.render.fps / float(anim.fps)
    n = len(anim.frames)
    end = int(start_frame) + max(n - 1, 0)
    scene.frame_start = int(start_frame)
    scene.frame_end = max(end, int(start_frame))
    scene.frame_set(int(start_frame))
    return int(start_frame), end


def _update():
    try:
        bpy.context.view_layer.update()
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- baking
def _local_rest(bone):
    """Rest frame of ``bone`` relative to its parent's rest frame (armature space when it has no parent)."""
    f = rig.frame_of(bone)
    return rig.frame_of(bone.parent).inverted() @ f if bone.parent is not None else f


def _is_const(vals, eps):
    v0 = vals[0]
    return all(abs(v - v0) <= eps for v in vals)


def _new_action(arm_obj, name):
    act = bpy.data.actions.new(name)
    act[PROP_ACTION] = True
    slot = act.slots.new(id_type="OBJECT", name=arm_obj.name)
    strip = act.layers.new("Layer").strips.new(type="KEYFRAME")
    bag = strip.channelbag(slot, ensure=True)
    ad = arm_obj.animation_data or arm_obj.animation_data_create()
    ad.action = act
    try:
        if ad.action_slot != slot:
            ad.action_slot = slot
    except (AttributeError, TypeError, RuntimeError):
        pass
    return act, bag


def _write_curve(bag, path, index, group, times, vals):
    fc = bag.fcurves.new(path, index=index, group_name=group)
    n = len(vals)
    kp = fc.keyframe_points
    kp.add(n)
    co = [0.0] * (2 * n)
    co[0::2] = times
    co[1::2] = vals
    kp.foreach_set("co", co)
    kp.foreach_set("interpolation", [_LINEAR] * n)
    fc.update()
    return fc


def _hair_preview(bone, parent_poses, fps):
    """Swing toward an inertial tip in armature space, keeping the authored joint length and twist."""
    links = [c for c in bone.children if c.get(physics.PROP_CHAIN) == bone.get(physics.PROP_CHAIN)
             and c.get(physics.PROP_SIM)]
    local = bone.parent.matrix_local.inverted() @ bone.matrix_local
    bases, poses = [], []
    tip = velocity = None
    if links:
        # A joint can only have one rotation. Aim along its longest simulated branch.
        child = max(links, key=lambda c: (c.head_local - bone.head_local).length_squared)
        end = bone.matrix_local.inverted() @ child.head_local
    for parent in parent_poses:
        frame = parent @ local
        basis = Matrix.Identity(4)
        if links and end.length > 1e-6:
            target = frame @ end
            if tip is None:
                tip, velocity = target.copy(), Vector((0, 0, 0))
            else:
                # Analytical critically damped spring, stable across clip frame rates.
                dt = 1.0 / fps
                rate = 32.0
                decay = math.exp(-rate * dt)
                delta = tip - target
                impulse = velocity + rate * delta
                tip = target + (delta + impulse * dt) * decay
                velocity = (velocity - rate * impulse * dt) * decay
                direction = frame.inverted() @ tip
                if direction.length > 1e-6:
                    swing = end.rotation_difference(direction)
                    angle = swing.angle
                    if angle > HAIR_SWING_RADIANS:
                        swing = Quaternion(swing.axis, HAIR_SWING_RADIANS)
                    basis = swing.to_matrix().to_4x4()
        poses.append(frame @ basis)
        bases.append(basis)
    return poses, bases


def apply_animation(anim, arm_obj, mode="game", strip_root_motion=False, start_frame=1, set_range=True,
                    set_fps=True, root_bone_names=("root_motion",), progress=None):
    """Bake ``anim`` onto ``arm_obj``.  Returns ``{bones, animated, keys, frames, skipped}``.

    mode               "game" = clip translations + rotations (hero proportions, like in Deadlock);
                       "rotation" / "rotation_only" = the armature's own bone lengths kept, rotations and bone
                       directions from the clip.
    strip_root_motion  hold the root-motion bone(s) at their first-frame translation (play in place).
    Bones the clip does not key keep their current pose (relative to their parent).
    """
    if mode not in MODES:
        raise ValueError("mode must be 'game' or 'rotation'")
    rot_only = mode != "game"
    if not anim.frames:
        raise ValueError("animation %r has no frames" % anim.name)
    names = getattr(anim, "bones", None)
    if not names:
        raise ValueError("animation %r carries no bone names (use formats.gltf / dmx_anim loaders)" % anim.name)
    parents = list(getattr(anim, "parents", None) or [])
    nframes = len(anim.frames)
    clip_of, skipped = map_clip_bones(anim, arm_obj)
    by_bone = {b: bi for bi, b in clip_of.items()}
    roots = {n.lower() for n in root_bone_names}

    if set_range:
        set_time_range(anim, start_frame, set_fps)
    _remove_our_action(arm_obj)

    bones = rig.parent_first(list(arm_obj.data.bones))
    pbones = arm_obj.pose.bones
    rest_mat = {b.name: b.matrix_local.copy() for b in bones}
    offset = {b.name: rig.offset_of(b) for b in bones}
    rest_local = {b.name: _local_rest(b) for b in bones}

    def is_root_clip(bi):
        return names[bi].lower() in roots

    def under_root(bi):
        p = parents[bi] if bi < len(parents) else -1
        return p >= 0 and names[p].lower() in roots

    # rotation-only: scale of the clip's placement of the bones directly under the root
    ratio = 1.0
    if rot_only:
        num = den = 0.0
        for b in bones:
            bi = by_bone.get(b.name)
            if bi is None or is_root_clip(bi) or under_root(bi):
                continue
            cl = Vector(convert.pos_to_bl(anim.frames[0].transforms[bi][0])).length
            if cl > 1e-9:
                num += rest_local[b.name].translation.length
                den += cl
        ratio = num / den if den > 1e-12 else 1.0

    # per bone, per frame: local frame (relative to the parent's posed frame)
    total = len(bones)
    locals_ = {}
    for n, b in enumerate(bones):
        if progress and n % 20 == 0:
            progress(0.5 * n / float(max(total, 1)), "Reading clip bones %d/%d" % (n, total))
        bi = by_bone.get(b.name)
        if bi is None:
            # not keyed: keep the current basis -> constant local frame
            pb = pbones[b.name]
            par = b.parent
            if par is not None:
                lm = (rest_mat[par.name].inverted() @ rest_mat[b.name]) @ pb.matrix_basis
                loc = offset[par.name] @ lm @ offset[b.name].inverted()
            else:
                loc = rest_mat[b.name] @ pb.matrix_basis @ offset[b.name].inverted()
            locals_[b.name] = [loc] * nframes
            continue
        bind_t = rest_local[b.name].translation
        bind_len = bind_t.length
        seq = []
        for fr in anim.frames:
            p, q = fr.transforms[bi]
            m = convert.quat_to_bl(q).normalized().to_matrix().to_4x4()
            t = Vector(convert.pos_to_bl(p))
            if rot_only:
                if is_root_clip(bi):
                    t = bind_t.copy()
                elif under_root(bi):
                    t = t * ratio
                else:
                    ln = t.length
                    t = t * (bind_len / ln) if ln > 1e-12 else bind_t.copy()
            m.translation = t
            seq.append(m)
        if is_root_clip(bi) and strip_root_motion:
            t0 = seq[0].translation.copy()
            for m in seq:
                m.translation = t0
        locals_[b.name] = seq

    # compose posed frames parents first and convert to matrix_basis
    #   pose matrix M = F @ B;  M = P_M @ (P_rest^-1 @ R) @ basis  =>  basis = R^-1 @ P_rest @ P_M^-1 @ M
    pose_m = {}
    basis = {}
    for n, b in enumerate(bones):
        if progress and n % 20 == 0:
            progress(0.5 + 0.4 * n / float(max(total, 1)), "Posing bones %d/%d" % (n, total))
        loc = locals_[b.name]
        par = b.parent
        if (par is not None and b.name not in by_bone and b.get(physics.PROP_EXTRA)
                and b.get(physics.PROP_KIND) == "hair" and b.get(physics.PROP_CHAIN)):
            pose_m[b.name], basis[b.name] = _hair_preview(b, pose_m[par.name], anim.fps or 30.0)
            continue
        r_inv = rest_mat[b.name].inverted()
        off = offset[b.name]
        ms, bs = [], []
        if par is None:
            for f in range(nframes):
                mm = loc[f] @ off
                ms.append(mm)
                bs.append(r_inv @ mm)
        else:
            pm = pose_m[par.name]
            pref = r_inv @ rest_mat[par.name]
            pf_inv = offset[par.name].inverted()
            for f in range(nframes):
                frame = pm[f] @ pf_inv @ loc[f]
                mm = frame @ off
                ms.append(mm)
                bs.append(pref @ pm[f].inverted() @ mm)
        pose_m[b.name] = ms
        if b.name in by_bone:
            basis[b.name] = bs

    stats = {"bones": 0, "joints": 0, "animated": 0, "keys": 0, "frames": nframes, "skipped": skipped}
    act, bag = _new_action(arm_obj, "%s_%s" % (arm_obj.name, anim.name or "clip"))
    times = [float(start_frame + i) for i in range(nframes)]
    for n, b in enumerate(bones):
        bs = basis.get(b.name)
        if bs is None:
            continue
        if progress and n % 20 == 0:
            progress(0.9 + 0.1 * n / float(max(total, 1)), "Keying bones %d/%d" % (n, total))
        pb = pbones[b.name]
        pb.rotation_mode = "QUATERNION"
        locs, quats = [], []
        prev = None
        for m in bs:
            t, q, _s = m.decompose()
            q.normalize()
            if prev is not None and prev.dot(q) < 0.0:
                q.negate()
            prev = q
            locs.append(t)
            quats.append(q)
        animated = False
        path_l = 'pose.bones["%s"].location' % bpy.utils.escape_identifier(b.name)
        path_r = 'pose.bones["%s"].rotation_quaternion' % bpy.utils.escape_identifier(b.name)
        for k in range(3):
            vals = [v[k] for v in locs]
            if _is_const(vals, _EPS_T):
                pb.location[k] = vals[0]
            else:
                _write_curve(bag, path_l, k, b.name, times, vals)
                stats["keys"] += nframes
                animated = True
        for k in range(4):
            vals = [q[k] for q in quats]
            if _is_const(vals, _EPS_R):
                pb.rotation_quaternion[k] = vals[0]
            else:
                _write_curve(bag, path_r, k, b.name, times, vals)
                stats["keys"] += nframes
                animated = True
        pb.scale = (1.0, 1.0, 1.0)
        stats["bones"] += 1
        stats["animated"] += 1 if animated else 0
    stats["joints"] = stats["bones"]
    act[PROP_MODE] = "rotation" if rot_only else "game"
    arm_obj[PROP_ANIM] = anim.name or ""
    try:
        act.frame_range = (times[0], times[-1] if nframes > 1 else times[0] + 1)
        act.use_frame_range = False
    except (AttributeError, TypeError, ValueError):
        pass
    scene = bpy.context.scene
    scene.frame_set(int(start_frame))
    if progress:
        progress(1.0, "Animation applied")
    return stats


# --------------------------------------------------------------------------- hero clips
def short_code(codename):
    c = (codename or "").strip()
    return c[5:] if c.lower().startswith("hero_") else c


def codename_of(arm_obj):
    """Hero codename of an armature (its group's ``s2_hero_codename``, else a ``<code>_hero/_fit/_swap`` name)."""
    col = groups.group_of(arm_obj) if arm_obj is not None else None
    if col is not None and groups.get_str(col, groups.ATTR_CODE):
        return short_code(groups.get_str(col, groups.ATTR_CODE))
    for nm in ([col.name] if col is not None else []) + ([arm_obj.name] if arm_obj is not None else []):
        base = re.sub(r"\.\d{3}$", "", nm)
        for suf in ("_hero", "_fit", "_swap"):
            if base.endswith(suf):
                return base[:-len(suf)]
    return ""


def settings():
    from ..core.pipeline import paths
    return paths.Settings()


def default_workspace(st=None):
    from ..core.pipeline import paths
    st = st or settings()
    ws = st.get("workspace") or os.path.join(os.path.dirname(paths.default_settings_path()), "workspace")
    return ws


def workspace_of(arm_obj=None, st=None):
    """Workspace folder: the armature's group ``s2_workspace``, else the settings' workspace."""
    col = groups.group_of(arm_obj) if arm_obj is not None else None
    ws = groups.get_str(col, groups.ATTR_WS) if col is not None else ""
    return ws or default_workspace(st)


def list_clips(codename, workspace=None, deadlock_root=None, refresh=False):
    """All clips of a hero (``pipeline.anim_export.ClipInfo``), sorted by name."""
    from ..core.pipeline import anim_export
    st = None
    if workspace is None or deadlock_root is None:
        st = settings()
    ws = workspace or default_workspace(st)
    dl = deadlock_root or (st.deadlock_root() if st else None)
    return anim_export.list_clips(short_code(codename), ws, dl, refresh=refresh)


def clips_probed(codename, workspace=None):
    from ..core.pipeline import anim_export
    return anim_export.clips_probed(short_code(codename), workspace or default_workspace())


def probe_clips(codename, workspace=None, deadlock_root=None, s2v=None, progress=None):
    """Hide the clips that have no bone animation (one Source2Viewer export of all of them)."""
    from ..core.pipeline import anim_export
    st = settings()
    return anim_export.probe_clips(short_code(codename), workspace or default_workspace(st),
                                   deadlock_root or st.deadlock_root(), s2v or st.source2viewer(), progress=progress)


def filter_clips(clips, text):
    """Clips whose name contains every word of ``text`` (case-insensitive)."""
    words = (text or "").lower().split()
    return [c for c in clips if all(w in c.name.lower() for w in words)]


def clip_is_cached(codename, clip_name, workspace=None):
    from ..core.pipeline import anim_export
    return os.path.isfile(anim_export.clip_cache_path(short_code(codename), clip_name, workspace or default_workspace()))


def load_clip(codename, name, workspace=None, deadlock_root=None, s2v=None, progress=None):
    """Export the clip on demand (Source2Viewer, cached in the workspace) and read it as a ``NamedAnimation``."""
    from ..core.pipeline import anim_export
    st = settings()
    ws = workspace or default_workspace(st)
    return anim_export.load_clip(short_code(codename), name, ws, deadlock_root or st.deadlock_root(),
                                 s2v or st.source2viewer(), progress=progress)


def load_animation_file(path, name=None, fps=30.0):
    """Clip(s) from a ``.glb`` / ``.gltf`` (Source2Viewer export) or a DMX animation; returns the first (or the
    one called ``name``)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        from ..core.formats import gltf
        anims = gltf.load_animations(path, names=[name] if name else None, fps=fps)
    else:
        from ..core.formats import dmx_anim
        anims = dmx_anim.load_animations(path, names=[name] if name else None)
    if not anims:
        raise ValueError("no animation found in %s" % path)
    return anims[0]


def load_and_apply(arm_obj, clip_name, mode="game", strip_root_motion=False, codename=None, workspace=None,
                   deadlock_root=None, s2v=None, progress=None):
    """List-free convenience for the UI: load ``clip_name`` of the armature's hero and bake it.
    Returns ``(anim, stats)``."""
    code = codename or codename_of(arm_obj)
    if not code:
        raise ValueError("No hero codename for %s: import the hero first or type its codename." % arm_obj.name)
    a = load_clip(code, clip_name, workspace or workspace_of(arm_obj), deadlock_root, s2v, progress)
    return a, apply_animation(a, arm_obj, mode=mode, strip_root_motion=strip_root_motion, progress=progress)


# --------------------------------------------------------------------------- replacing the hero's clips
def set_replacement(arm_obj, clip_name, own_length=False):
    """Make the armature's current action the new version of the hero's clip ``clip_name`` (None: no longer).
    ``own_length``: the clip takes the action's length instead of the original's (menus only)."""
    act = arm_obj.animation_data.action if arm_obj.animation_data else None
    if act is None:
        raise ValueError("%s has no animation to use: load a clip and change it first." % arm_obj.name)
    if clip_name is None:
        if PROP_REPLACES in act:
            del act[PROP_REPLACES]
        return act
    for a in replacements().values():
        if a[0].get(PROP_REPLACES) == clip_name:
            del a[0][PROP_REPLACES]
    _key_everything(arm_obj, act)
    act[PROP_REPLACES] = clip_name
    act["s2_replaces_on"] = arm_obj.name
    act[PROP_REST] = json.dumps(_rest_pose(arm_obj))
    act[PROP_OWN_LENGTH] = 1 if own_length else 0
    act.use_fake_user = True
    return act


def _rest_pose(arm_obj):
    """``{bone: numbers}`` an action's keys depend on; physics bones aside."""
    out = {}
    for b in arm_obj.data.bones:
        if not physics.is_extra(b):
            par = b.parent.matrix_local.inverted() if b.parent is not None else Matrix.Identity(4)
            out[b.name] = [round(x, 5) for m in (par @ b.matrix_local, rig.offset_of(b)) for row in m[:3] for x in row]
    return out


def moved_bones(act, arm_obj):
    """Bones whose rest pose changed since ``act`` was made to replace a clip: it plays differently now."""
    try:
        old = json.loads(act.get(PROP_REST) or "{}")
    except ValueError:
        return []
    new = _rest_pose(arm_obj)
    return sorted(n for n, v in old.items() if n in new and max(abs(a - b) for a, b in zip(v, new[n])) > 2e-3)


def _key_everything(arm_obj, act):
    """Key the channels ``act`` leaves to the pose, so it plays the same whatever was on the skeleton before."""
    keyed = {(fc.data_path, fc.array_index) for layer in act.layers for strip in layer.strips
             for bag in strip.channelbags for fc in bag.fcurves}
    start = int(round(act.frame_range[0]))
    scene = bpy.context.scene
    current = scene.frame_current
    scene.frame_set(start)
    rotation = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}
    for pb in arm_obj.pose.bones:
        for path in ("location", rotation.get(pb.rotation_mode, "rotation_euler")):
            full = 'pose.bones["%s"].%s' % (bpy.utils.escape_identifier(pb.name), path)
            for k in range(len(getattr(pb, path))):
                if (full, k) not in keyed:
                    pb.keyframe_insert(path, index=k, frame=start)
    scene.frame_set(current)


def check_replaceable(arm_obj, clip_name):
    """Raise ``core.pipeline.clips.ClipError`` when the hero's clip can't be rebuilt.  Returns whether one of the
    game's animation graphs plays it."""
    import tempfile
    from ..core.pipeline import anim_export, clips
    if clip_name.startswith("dmx/"):
        raise clips.ClipError("%s is not a gameplay animation: it can't be replaced." % clip_name[4:])
    st = settings()
    ws = workspace_of(arm_obj, st)
    folder = anim_export.model_path(codename_of(arm_obj), ws, st.deadlock_root()).rsplit("/", 1)[0]
    with tempfile.TemporaryDirectory(prefix="s2clip_") as tmp:
        path = "%s/clips/%s" % (folder, clip_name)
        clips.check(clips.extract(st.deadlock_root(), path, tmp, st.source2viewer()))
    return clips.is_played(st.deadlock_root(), path)


def replacements():
    """``{clip name: (action, armature object)}`` of the actions made to replace a clip."""
    out = {}
    for act in bpy.data.actions:
        name = act.get(PROP_REPLACES)
        arm = bpy.data.objects.get(act.get("s2_replaces_on") or "")
        if name and arm is not None and arm.type == "ARMATURE":
            out[name] = (act, arm)
    return out


def sample_action(act, arm_obj, full=None):
    """``{Source bone name: [(position or None, rotation)] per frame}``: the poses of ``act``, local to each bone's
    parent.  ``full``: include positions (default: only where the armature is at the hero's bone lengths, i.e. the
    hero's own or a clip baked "game-accurate"; elsewhere the clip's original positions have to be kept)."""
    if full is None:
        full = groups.kind_of(groups.group_of(arm_obj)) == "hero" or act.get(PROP_MODE) == "game"
    scene = bpy.context.scene
    ad = arm_obj.animation_data or arm_obj.animation_data_create()
    saved = (ad.action, scene.frame_current, {pb.name: pb.matrix_basis.copy() for pb in arm_obj.pose.bones})
    first, last = (int(round(x)) for x in act.frame_range)
    bones = rig.parent_first([b for b in arm_obj.data.bones if not physics.is_extra(b)])
    offset = {b.name: rig.offset_of(b).inverted() for b in bones}
    out = {rig.s2_name(b): [] for b in bones}
    try:
        for pb in arm_obj.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        ad.action = act
        if getattr(ad, "action_slot", None) is None and len(getattr(act, "slots", ())):
            ad.action_slot = act.slots[0]
        for f in range(first, max(last, first) + 1):
            scene.frame_set(f)
            frames = {b.name: arm_obj.pose.bones[b.name].matrix @ offset[b.name] for b in bones}
            for b in bones:
                m = frames[b.name]
                if b.parent is not None and b.parent.name in frames:
                    m = frames[b.parent.name].inverted() @ m
                pos, rot = convert.matrix_to_source(m)
                out[rig.s2_name(b)].append((tuple(pos) if full else None, tuple(rot)))
    finally:
        ad.action = saved[0]
        scene.frame_set(saved[1])
        if saved[0] is None:
            for name, m in saved[2].items():
                arm_obj.pose.bones[name].matrix_basis = m
        _update()
    return out


def load_own_animation(path, custom_col, hero_col, fit_arm, clip_name, name=None, fps=30.0, speed=1.0, hide=(),
                       loop=False, yaw=0.0, workspace=None):
    """Read an animation made for the custom model (``.fbx`` / ``.glb`` / ``.blend`` with its skeleton) as one for
    the hero, standing in for the hero's ``clip_name``.  ``name``: which of the file's animations (default: the
    longest); ``speed``: play it faster (for clips the game slows down); ``hide``: see ``core.retarget``;
    ``loop``: blend its end into its start; ``yaw``: degrees to turn it to the left.
    Returns a ``NamedAnimation`` for :func:`apply_animation`."""
    import math as m_
    from . import exporter, hero_workflow as hw, model_import
    from ..core import retarget as R
    scene = bpy.context.scene
    keep = (scene.render.fps, scene.render.fps_base, scene.frame_current, scene.frame_start, scene.frame_end)
    before = {k: set(getattr(bpy.data, k)) for k in ("objects", "actions", "armatures", "meshes", "materials",
                                                     "images", "collections", "shape_keys")}
    col = bpy.data.collections.new("s2anim")
    scene.collection.children.link(col)
    try:
        model_import._load_file(path, col, set(scene.collection.all_objects), anim=True)
        bm = hw.bone_map_for(custom_col, hero_col, physics=False)
        arms = [o for o in col.all_objects if o.type == "ARMATURE"]
        arm = max(arms, key=lambda o: sum(b in o.data.bones for b in bm), default=None)
        bm = {k: v for k, v in bm.items() if arm is not None and k in arm.data.bones}
        if "pelvis" not in {v.lower() for v in bm.values()}:
            raise ValueError("%s has no skeleton like the model's." % os.path.basename(path))
        acts = [a for a in bpy.data.actions if a not in before["actions"]
                and any(fc.data_path.startswith("pose.bones") for la in a.layers for st in la.strips
                        for bag in st.channelbags for fc in bag.fcurves)]
        if name is not None:
            acts = [a for a in acts if name.lower() in a.name.lower()]
        if not acts:
            raise ValueError("%s has no animation%s." % (os.path.basename(path), " called %s" % name if name else ""))
        act = max(acts, key=lambda a: a.frame_range[1] - a.frame_range[0])
        ad = arm.animation_data or arm.animation_data_create()
        ad.action = act
        if getattr(ad, "action_slot", None) is None and len(act.slots):
            ad.action_slot = act.slots[0]
        file_fps = scene.render.fps / scene.render.fps_base
        mw = arm.matrix_world.copy()

        def world(get):
            return {b: convert.matrix_to_source(convert.no_scale(mw @ get(b))) for b in bm}

        rest = world(lambda b: arm.data.bones[b].matrix_local)
        first, last = act.frame_range
        count = max(2, int(round((last - first) / file_fps / speed * fps)) + 1)
        frames = []
        for k in range(count):
            t = first + (last - first) * k / (count - 1)
            scene.frame_set(int(m_.floor(t)), subframe=t - m_.floor(t))
            frames.append(world(lambda b: arm.pose.bones[b].matrix))
        raw = groups.get_str(custom_col, hw.ATTR_FIT)
        placed = json.loads(raw) if raw else {}
        half = m_.radians(placed.get("rotate_z", 0.0)) * 0.5
        base = load_clip(codename_of(fit_arm), clip_name, workspace or workspace_of(fit_arm))
        out = R.retarget(rest, frames, bm, exporter.collect_skeleton(fit_arm)[0], hw.hero_skeleton(hero_col), base,
                         placed.get("scale", 1.0), (0.0, 0.0, m_.sin(half), m_.cos(half)), fps, hide=hide, yaw=yaw)
        if loop:
            R.loop(out)
        return out
    finally:
        for k in ("objects", "actions", "collections", "meshes", "armatures", "shape_keys", "materials", "images"):
            data = getattr(bpy.data, k)
            for x in [x for x in data if x not in before[k]]:
                if k != "shape_keys":
                    data.remove(x)
        scene.render.fps, scene.render.fps_base, scene.frame_start, scene.frame_end = keep[0], keep[1], keep[3], keep[4]
        scene.frame_set(keep[2])
