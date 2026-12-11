"""Play Deadlock's cloth simulation over the fit skeleton's animation: the physics bones get keys in its action.

Skirts and coats move chain by chain even when Build makes a sheet of them.
"""
from __future__ import annotations

import bpy
from mathutils import Matrix

from . import anim, convert, exporter, physics, rig
from ..core import cloth_model, cloth_sim, physics as P, scene as S
from ..core.pipeline import vmdl

WARM_UP = 1.0                          # seconds on the first pose, for the cloth to come to rest
LOOP_WARM_UP = 4.0                     # at most this much of a looping animation is played first


def _frame(m, bone):
    """Source (position, rotation) of a bone from its pose matrix."""
    pos, rot = convert.matrix_to_source(m @ rig.offset_of(bone).inverted())
    return tuple(pos), tuple(rot)


def _mul(a, b):
    return tuple(x + y for x, y in zip(a[0], S.quat_rotate(a[1], b[0]))), S.quat_mul(a[1], b[1])


def _inv(a):
    q = S.quat_conj(a[1])
    return tuple(-x for x in S.quat_rotate(q, a[0])), q


def _shift(pose, dx):
    return (pose[0][0] + dx,) + tuple(pose[0][1:]), pose[1]


def setup(arm, doc=None, stiffness=None, collide=False, wide=False, skip=(), feel=None, hits=None, wind=False):
    """``[{"joints" (as for ``cloth_model``), "bones" (Blender names), "anchor", "rest" (poses local to it)}]`` and the
    settings joints get when they don't name them.  ``skip``: kinds left out."""
    skel, names = exporter.collect_skeleton(arm)
    world = skel.world_transforms()
    index = {b.name: i for i, b in enumerate(skel.bones)}
    table = vmdl._chain_attrs(doc) if doc is not None else None
    out = []
    for ch in physics.chains_of(arm):
        if ch.kind in skip or len(ch.joints) < 2:
            continue
        params = P.joint_params(ch, 1.0, (stiffness or {}).get(ch.kind, 1.0), collide=collide, wide=wide,
                                feel=(feel or {}).get(ch.kind), hits=hits, wind=wind)
        joints = [{"name": d["joint_name"], "parent": d.get("joint_parent"), "params": d,
                   "pos": tuple(world[index[j.name]][0]), "rot": tuple(world[index[j.name]][1])}
                  for j, d in zip(ch.joints, params)]
        bones = [names[index[j.name]] for j in ch.joints]
        parent = arm.data.bones[bones[0]].parent
        rest = _inv(_frame(parent.matrix_local, parent)) if parent else ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        out.append({"joints": joints, "bones": bones, "anchor": parent.name if parent else None,
                    "rest": [_mul(rest, (j["pos"], j["rot"])) for j in joints]})
    return out, cloth_model.attrs_defaults(table)


def bake(arm, meshes=(), doc=None, stiffness=None, collide=False, wide=False, skip=(), speed=0.0, progress=None,
         feel=None, body=False, wind=False):
    """Simulate the physics bones over the armature's action and key them there.  ``doc``: the hero's vmdl;
    ``speed``: how fast the hero runs forward meanwhile (inches a second).  Returns (bones keyed, frames)."""
    ad = arm.animation_data
    act = ad.action if ad is not None else None
    if act is None:
        raise ValueError("Load an animation on your model first.")
    solid = physics.body_shapes(arm, meshes) if body and meshes else []
    hits = physics.body_hits(arm, solid, collide) if solid else None
    chains, defaults = setup(arm, doc, stiffness, collide, wide, skip, feel, hits, wind)
    if not chains:
        raise ValueError("The model has no physics bones to move.")
    sim = cloth_sim.ClothSim([c["joints"] for c in chains], None, [defaults] * len(chains))
    by_s2 = {rig.s2_name(b): b.name for b in arm.data.bones}
    shapes = [(by_s2[n], *r, 1 if solid else 15) for n, *r in physics.body_capsules(arm, meshes)] if collide and meshes else []
    shapes += [(by_s2[n], p0, p1, r0, r1, 1 << layer) for n, p0, p1, r0, r1, layer in solid]

    scene = bpy.context.scene
    first, last = (int(round(x)) for x in act.frame_range)
    count = max(last - first, 0) + 1
    fps = scene.render.fps / scene.render.fps_base
    wanted = {c["anchor"] for c in chains if c["anchor"]} | {s[0] for s in shapes}
    current, poses, matrices = scene.frame_current, [], []
    for f in range(first, first + count):
        scene.frame_set(f)
        m = {n: arm.pose.bones[n].matrix.copy() for n in wanted}
        matrices.append(m)
        poses.append({n: _frame(x, arm.data.bones[n]) for n, x in m.items()})

    home = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))

    def at(seconds, travelled):
        x = min(max(seconds * fps, 0.0), count - 1)
        k = min(int(x), count - 1)
        a, b = poses[k], poses[min(k + 1, count - 1)]
        bones = {n: _shift(cloth_sim.lerp_pose(a[n], b[n], x - k), travelled) for n in wanted}
        start = _shift(home, travelled)
        pose = [[_mul(bones.get(c["anchor"], start), r) for r in c["rest"]] for c in chains]
        caps = []
        for n, p0, p1, r0, r1, bits in shapes:
            caps.append((_mul(bones[n], (p0, home[1]))[0], _mul(bones[n], (p1, home[1]))[0], r0, r1, bits))
        return pose, caps

    rate = cloth_sim.RATE
    length = (count - 1) / fps
    loops = count > 2 and all(max(abs(x - y) for x, y in zip(poses[0][n][0], poses[-1][n][0])) < 1.0
                              and abs(sum(x * y for x, y in zip(poses[0][n][1], poses[-1][n][1]))) > 0.995
                              for n in wanted)
    warm = int((min(length, LOOP_WARM_UP) if loops else WARM_UP) * rate)
    steps = int(length * rate) + 1
    sim.reset(at(length - warm / rate if loops else 0.0, 0.0)[0])
    for k in range(warm):
        sim.step(*at(length - (warm - k) / rate if loops else 0.0, speed * k / rate))
    made = []
    for k in range(steps + 1):
        if progress and k % 64 == 0:
            progress(0.8 * k / (steps + 1.0), "Simulating")
        travelled = speed * (warm + k) / rate
        pose, caps = at(k / rate, travelled)
        sim.step(pose, caps)
        made.append([[_shift(p, -travelled) for p in c] for c in sim.bones(pose)])

    strip = act.layers[0].strips[0]
    bag = strip.channelbag(ad.action_slot, ensure=True)
    times = [float(first + k) for k in range(count)]
    keyed = 0
    for c, chain in enumerate(chains):
        final = {}
        for j, name in enumerate(chain["bones"]):
            bone = arm.data.bones[name]
            par = bone.parent
            rest = (par.matrix_local.inverted() @ bone.matrix_local) if par else bone.matrix_local
            rest_inv, off = rest.inverted(), rig.offset_of(bone)
            final[name] = []
            locs, quats = [], []
            for k in range(count):
                x = min(k / fps * rate, steps)
                i = min(int(x), steps)
                p, q = cloth_sim.lerp_pose(made[i][c][j], made[min(i + 1, steps)][c][j], x - i)
                m = convert.matrix_from_source(p, q) @ off
                final[name].append(m)
                above = final[par.name][k] if par and par.name in final else matrices[k][par.name] if par \
                    else Matrix.Identity(4)
                loc, quat, _s = (rest_inv @ above.inverted() @ m).decompose()
                if quats and quats[-1].dot(quat) < 0.0:
                    quat.negate()
                locs.append(loc)
                quats.append(quat)
            pb = arm.pose.bones[name]
            pb.rotation_mode = "QUATERNION"
            base = 'pose.bones["%s"].' % bpy.utils.escape_identifier(name)
            for fc in [fc for fc in bag.fcurves if fc.data_path.startswith(base)]:
                bag.fcurves.remove(fc)
            for k in range(3):
                anim._write_curve(bag, base + "location", k, name, times, [v[k] for v in locs])
            for k in range(4):
                anim._write_curve(bag, base + "rotation_quaternion", k, name, times, [v[k] for v in quats])
            keyed += 1
    scene.frame_set(current)
    return keyed, count
