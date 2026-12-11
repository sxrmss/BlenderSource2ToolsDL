"""Physics bones in Blender: the model's hair / cloth / jiggle chains added to the fit skeleton.

    chains, rigid = detect(custom_arm, fit_arm, bone_map, meshes)   # what the model's own rig offers
    extra = add_to_fit(fit_arm, custom_arm, chains, bone_map)       # new bones, {custom bone: fit bone}
    bind_to_fit(meshes, fit_arm, "retarget", {**bone_map, **extra}) # their weights are kept
    ...
    write_vmdl(doc, fit_arm, meshes)                                # ClothChain / JiggleBone nodes at Build

The hero's own bones are never touched: physics bones are EXTRA bones appended to the fit skeleton, each hanging
from a hero bone.  Nothing animates them; Deadlock's cloth solver moves them at runtime.

Everything about a chain is stored on its bones, so chains survive saving, renaming and hand edits and Build reads
them back from the armature:

    s2_extra       1 on every bone that is not a hero bone
    s2_phys_chain  chain name (the same on every joint of the chain)
    s2_phys_kind   "hair" / "skirt" / "coat" / "ribbon" / "tail" / "accessory" / "cloth" / "breast"
    s2_phys_sim    1 = simulated particle, 0 = the pinned chain root
    s2_phys_end    1 = unweighted end joint (gives the last bone something to aim at)
    s2_phys_src    name of the bone in the custom rig it came from
"""
from __future__ import annotations

import bpy
from mathutils import Matrix, Vector

from ..core import cloth_proxy as CP
from ..core import physics as P
from ..core import scene as S
from . import convert, exporter, groups, rig, skin_tools

PROP_EXTRA = "s2_extra"
PROP_CHAIN = "s2_phys_chain"
PROP_KIND = "s2_phys_kind"
PROP_SIM = "s2_phys_sim"
PROP_END = "s2_phys_end"
PROP_SRC = "s2_phys_src"
PROP_STIFF = "s2_phys_stiffness"      # on the armature object: {kind: multiplier} as JSON (optional)
PROP_PROXY = "s2_cloth_proxy"         # on a mesh object: it is a cloth proxy, not part of the model
PROP_DEFAULT = "s2_default"           # same key as skeleton_fit.PROP_DEFAULT (no import cycle)
CAPSULE_BONES = ("leg_upper_L", "leg_upper_R", "leg_lower_L", "leg_lower_R")
JIGGLE_MODES = ("chain", "jiggle")
# Default length of a chain made by add_chain, as a fraction of the model's height.
CHAIN_LENGTH = {"hair": 0.17, "skirt": 0.25, "coat": 0.4, "sleeve": 0.12, "ribbon": 0.2, "tail": 0.3,
                "accessory": 0.08, "cloth": 0.2, "breast": 0.06}
DEFAULT_HEIGHT = 1.8

__all__ = ["detect", "add_to_fit", "smooth_weights", "chains_of", "is_extra", "extra_bones", "hero_bones", "remove_chains",
           "tag_chain", "untag", "add_chain", "chain_length", "model_height", "body_capsules", "cloth_proxies", "is_proxy", "set_proxy",
           "write_vmdl", "summary",
           "PROP_EXTRA", "PROP_CHAIN", "PROP_KIND", "PROP_SIM", "PROP_END"]


class PhysicsError(RuntimeError):
    pass


# --------------------------------------------------------------------------- queries
def is_extra(bone) -> bool:
    return bool(bone.get(PROP_EXTRA))


def extra_bones(arm):
    return [b for b in arm.data.bones if is_extra(b)]


def hero_bones(arm):
    return [b for b in arm.data.bones if not is_extra(b)]


def _bone_weights(meshes, arm):
    """{bone name: summed weight} over ``meshes`` (their vertex groups naming a bone of ``arm``)."""
    out = {}
    bones = arm.data.bones
    for m in meshes:
        idx = {g.index: g.name for g in m.vertex_groups if g.name in bones}
        for v in m.data.vertices:
            for g in v.groups:
                n = idx.get(g.group)
                if n is not None and g.weight > 0.0:
                    out[n] = out.get(n, 0.0) + g.weight
    return out


def _middles(meshes, arm):
    """{bone: middle of the vertices it carries} in world Source inches."""
    tot = {}
    for m in meshes:
        names = {g.index: g.name for g in m.vertex_groups if g.name in arm.data.bones}
        for v in m.data.vertices:
            p = convert.pos_to_source(m.matrix_world @ v.co)
            for g in v.groups:
                n = names.get(g.group)
                if n is not None and g.weight > 0.0:
                    t = tot.setdefault(n, [0.0, 0.0, 0.0, 0.0])
                    for k in range(3):
                        t[k] += p[k] * g.weight
                    t[3] += g.weight
    return {n: tuple(x / t[3] for x in t[:3]) for n, t in tot.items()}


# --------------------------------------------------------------------------- detect
def detect(custom_arm, fit_arm, bone_map, meshes=None, kinds=None):
    """Chains of the custom rig worth simulating (``core.physics.detect_chains``).  Joint ``source`` names are the
    custom armature's Blender bone names; positions are Source space (inches).  Returns ``(chains, rigid)``."""
    skel, names = exporter.collect_skeleton(custom_arm, world=True)
    for b, n in zip(skel.bones, names):
        b.name = n
    # Several source joints can legitimately share one native physics bone.
    _, fallback = skin_tools.resolve_joint_map(names, skin_tools.as_bone_map(bone_map), fit_arm, custom_arm)
    mapped = set(names).difference(fallback)
    if meshes is None:
        col = groups.group_of(custom_arm)
        meshes = [m for m in (groups.meshes_of(col) if col is not None else [])
                  if groups.mesh_armature(m) is custom_arm]
    weights = {}
    hints = {}
    for mesh in meshes:
        kind = P.classify(mesh.name)
        for bone, weight in _bone_weights([mesh], custom_arm).items():
            weights[bone] = weights.get(bone, 0.0) + weight
            if kind:
                hints.setdefault(bone, set()).add(kind)
    mesh_kinds = {bone: next(iter(v)) for bone, v in hints.items() if len(v) == 1}
    chains, rigid = P.detect_chains(skel, mapped, weights if meshes else None, kinds, mesh_kinds=mesh_kinds)
    zs = [w[0][2] for w in skel.world_transforms()] or [0.0]
    P.lengthen_tips(chains, _middles(meshes, custom_arm), max(zs) - min(zs))
    return chains, rigid


# --------------------------------------------------------------------------- add to the fit skeleton
def _joint_frame(pos, aim, up=Vector((0.0, 0.0, 1.0))):
    """Frame at ``pos`` whose Source X axis points at ``aim`` (the cloth compiler requires chain joints to be
    aligned along X), with Z as close to ``up`` as possible.  Source X is the frame's -Y column in Blender."""
    d = (aim - pos)
    if d.length < 1e-8:
        d = Vector((0.0, 0.0, -1.0))
    d.normalize()
    z = up - d * up.dot(d)
    if z.length < 1e-5:
        z = Vector((0.0, -1.0, 0.0)) - d * Vector((0.0, -1.0, 0.0)).dot(d)
    z.normalize()
    y = -d
    x = y.cross(z).normalized()
    m = Matrix((x, y, z)).transposed().to_4x4()
    m.translation = pos
    return m


def add_to_fit(fit_arm, custom_arm, chains, bone_map, replace=True):
    """Create the joints of ``chains`` as extra bones of the fit skeleton, where the custom rig has them.

    Chain roots hang from the fit bone their anchor maps to (through ``bone_map``, else the nearest mapped
    ancestor).  Returns ``{custom bone name: new fit bone name}``: add it to the bone map before binding so the
    weights of those bones are kept instead of falling back to the body.
    """
    if not chains:
        return {}
    if replace:
        remove_chains(fit_arm, [c.name for c in chains], by_source=True)
    bm = skin_tools.as_bone_map(bone_map)
    anchors, _fb = skin_tools.resolve_joint_map([c.anchor for c in chains if c.anchor], bm, fit_arm, custom_arm)
    root = skin_tools.hierarchy(fit_arm)[0]
    used = {rig.s2_name(b).lower() for b in fit_arm.data.bones} | {b.name.lower() for b in fit_arm.data.bones}
    inv = fit_arm.matrix_world.inverted()
    plan = []                    # (chain, [names], [positions in fit space])
    for ch in chains:
        names, pts = [], []
        for j in ch.joints:
            if j.end:
                parent = names[j.parent]
                nm = P.ascii_name(parent + "_end", used)
            else:
                nm = P.ascii_name(j.source, used, fallback=ch.kind)
            names.append(nm)
            pts.append(inv @ Vector(convert.pos_to_bl(j.pos)))
        plan.append((ch, names, pts))

    out, made = {}, []
    with rig.edit_mode(fit_arm) as ebs:
        for ch, names, pts in plan:
            kids = {}
            for k, j in enumerate(ch.joints):
                if j.parent >= 0:
                    kids.setdefault(j.parent, []).append(k)
            ebones = []
            for k, j in enumerate(ch.joints):
                child = kids.get(k, [None])[0]
                if child is not None:
                    aim = pts[child]
                elif j.parent >= 0:
                    aim = pts[k] + (pts[k] - pts[j.parent])
                else:
                    aim = pts[k] + Vector((0.0, 0.0, -1.0))
                frame = _joint_frame(pts[k], aim)
                off = rig.aim_offset(frame, aim)
                length = (aim - pts[k]).length if child is not None else 0.0
                if length < rig.MIN_LEN:
                    length = max((pts[k] - pts[j.parent]).length * 0.5 if j.parent >= 0 else rig.LEAF_LEN, rig.MIN_LEN)
                eb = ebs.new(names[k])
                eb.length = length
                eb.matrix = rig.bone_matrix(frame, off)
                eb.length = length
                eb.use_connect = False
                if j.parent >= 0:
                    eb.parent = ebones[j.parent]
                else:
                    eb.parent = ebs.get(anchors.get(ch.anchor) or root)
                eb.use_deform = not j.end
                eb[rig.PROP_NAME] = names[k]
                rig.set_offset(eb, off)
                eb[PROP_EXTRA] = 1
                eb[PROP_CHAIN] = names[0]
                eb[PROP_KIND] = ch.kind
                eb[PROP_SIM] = 1 if j.simulate else 0
                eb[PROP_END] = 1 if j.end else 0
                eb[PROP_SRC] = j.source
                ebones.append(eb)
                made.append(eb.name)
                if j.source and not j.end:
                    out[j.source] = eb.name
    _finish_new_bones(fit_arm, made)
    return out


def _finish_new_bones(fit_arm, names):
    """``s2_default`` (local frame, what reset / match-proportions read) and a colour for new bones."""
    for n in names:
        b = fit_arm.data.bones.get(n)
        if b is None:
            continue
        f = rig.frame_of(b)
        loc = rig.frame_of(b.parent).inverted() @ f if b.parent is not None else f
        b[PROP_DEFAULT] = rig._flat(loc)
        try:
            b.color.palette = "THEME09" if b.get(PROP_SIM) else "THEME03"
        except (AttributeError, TypeError):
            pass
    bpy.context.view_layer.update()


# --------------------------------------------------------------------------- read back / edit
def chains_of(arm):
    """The chains stored on ``arm``'s bones as ``core.physics.Chain`` objects (joint names = Source names,
    positions in Source inches, armature space).  A chain whose bones were split apart by hand comes back as
    several chains."""
    skel, names = exporter.collect_skeleton(arm)
    world = [w[0] for w in skel.world_transforms()]
    index = {n: i for i, n in enumerate(names)}
    bones = arm.data.bones
    members = {}
    for n in names:                                    # parents first
        b = bones[n]
        c = b.get(PROP_CHAIN)
        if c:
            members.setdefault(c, []).append(n)
    chains = []
    for cname, bns in members.items():
        inside = set(bns)
        roots = [n for n in bns if bones[n].parent is None or bones[n].parent.name not in inside]
        for r in roots:
            joints, where = [], {}

            def add(n, parent):
                b = bones[n]
                where[n] = len(joints)
                joints.append(P.Joint(b.get(PROP_SRC) or "", parent, parent >= 0 and bool(b.get(PROP_SIM, 1)),
                                      world[index[n]], end=bool(b.get(PROP_END)), weighted=not b.get(PROP_END),
                                      name=skel.bones[index[n]].name))
                for c in b.children:
                    if c.name in inside:
                        add(c.name, where[n])

            add(r, -1)
            b = bones[r]
            chains.append(P.Chain(skel.bones[index[r]].name, b.get(PROP_KIND) or "cloth",
                                  rig.s2_name(b.parent) if b.parent else "", joints))
    return chains


def summary(arm):
    """``[(chain name, kind, joints, simulated)]`` for the UI."""
    return [(c.name, c.kind, len([j for j in c.joints if not j.end]), len([j for j in c.joints if j.simulate]))
            for c in chains_of(arm)]


def _merge_weights_to_parent(arm, names, meshes=None):
    """Give the weights of bones ``names`` to their nearest surviving ancestor (meshes bound to ``arm``)."""
    names = set(names)
    target = {}
    for n in names:
        b = arm.data.bones.get(n)
        p = b.parent if b is not None else None
        while p is not None and p.name in names:
            p = p.parent
        target[n] = p.name if p is not None else None
    if meshes is None:
        meshes = [o for o in bpy.data.objects if o.type == "MESH" and groups.mesh_armature(o) is arm]
    for m in meshes:
        gidx = {g.index: g.name for g in m.vertex_groups}
        if not names.intersection(gidx.values()):
            continue
        moves = {}
        for v in m.data.vertices:
            for g in v.groups:
                n = gidx.get(g.group)
                if n in names and g.weight > 0.0 and target.get(n):
                    moves.setdefault(target[n], []).append((v.index, g.weight))
        for tgt, items in moves.items():
            vg = m.vertex_groups.get(tgt) or m.vertex_groups.new(name=tgt)
            for vi, w in items:
                vg.add([vi], w, "ADD")
        for n in names:
            vg = m.vertex_groups.get(n)
            if vg is not None:
                m.vertex_groups.remove(vg)


def remove_chains(arm, chain_names=None, by_source=False, meshes=None):
    """Delete the bones of the given chains (all when None); their weights go to the bone they hung from.
    ``by_source``: ``chain_names`` are custom-rig bone names (re-detecting replaces what it made before).
    Returns the number of bones removed."""
    wanted = None if chain_names is None else set(chain_names)
    doomed = []
    for b in arm.data.bones:
        if not is_extra(b) or not b.get(PROP_CHAIN):
            continue
        if wanted is None:
            doomed.append(b.name)
        elif by_source:
            root = arm.data.bones.get(b.get(PROP_CHAIN))
            if root is not None and (root.get(PROP_SRC) in wanted):
                doomed.append(b.name)
        elif b.get(PROP_CHAIN) in wanted:
            doomed.append(b.name)
    if not doomed:
        return 0
    _merge_weights_to_parent(arm, doomed, meshes)
    with rig.edit_mode(arm) as ebs:
        for n in doomed:
            eb = ebs.get(n)
            if eb is not None:
                ebs.remove(eb)
    return len(doomed)


def tag_chain(arm, bone_names, kind="cloth"):
    """Make the given EXTRA bones one chain of ``kind``: the topmost is the pinned root, the rest are simulated.
    Bones must form one tree.  Returns the chain name."""
    if kind not in P.KINDS:
        raise PhysicsError("unknown kind %r" % kind)
    bones = arm.data.bones
    sel = [n for n in skin_tools.hierarchy(arm) if n in set(bone_names)]
    if not sel:
        raise PhysicsError("Select the bones of the chain first.")
    hero = [n for n in sel if not is_extra(bones[n])]
    if hero:
        raise PhysicsError("%s is a hero bone: only added bones can be simulated." % hero[0])
    inside = set(sel)
    roots = [n for n in sel if bones[n].parent is None or bones[n].parent.name not in inside]
    if len(roots) != 1:
        raise PhysicsError("The selected bones are %d separate chains: select one chain at a time." % len(roots))
    for n in sel:
        b = bones[n]
        b[PROP_CHAIN] = roots[0]
        b[PROP_KIND] = kind
        b[PROP_SIM] = 0 if n == roots[0] else 1
    return roots[0]


def untag(arm, bone_names):
    """Stop simulating the given extra bones (they stay as plain rigid bones)."""
    k = 0
    for n in bone_names:
        b = arm.data.bones.get(n)
        if b is not None and b.get(PROP_CHAIN):
            for key in (PROP_CHAIN, PROP_KIND, PROP_SIM):
                if key in b:
                    del b[key]
            k += 1
    return k


def model_height(arm, meshes=None):
    """Height of ``meshes`` (or of ``arm``'s bones when there are none) in armature space, in metres."""
    inv = arm.matrix_world.inverted()
    zs = [(inv @ m.matrix_world @ Vector(c)).z for m in (meshes or []) for c in m.bound_box]
    if not zs:
        zs = [p.z for b in arm.data.bones for p in (b.head_local, b.tail_local)]
    return max(zs) - min(zs) if zs else 0.0


def chain_length(kind, height):
    """Default total length of a new chain of ``kind`` on a model ``height`` metres tall."""
    return CHAIN_LENGTH.get(kind, CHAIN_LENGTH["cloth"]) * (height if height > 0.1 else DEFAULT_HEIGHT)


def add_chain(arm, parent, count=2, kind="hair", name=None, start=None, direction=(0.0, 0.0, -1.0), length=None,
              meshes=None, tip=None):
    """Add a NEW chain of ``count`` bones (plus an end joint) under the bone ``parent`` for a model that has no
    physics bones of its own.  ``start``: position of the first joint (armature space, default: 4 cm below the
    parent's joint); ``length``: length of each bone in metres (default: ``chain_length`` of the model split over
    ``count``); ``tip``: armature-space point the chain ends at (sets direction and length).  Empty vertex groups
    are added to ``meshes`` so the bones can be painted.  Returns the new bone names (root first, end joint last)."""
    if kind not in P.KINDS:
        raise PhysicsError("unknown kind %r" % kind)
    pb = arm.data.bones.get(parent)
    if pb is None:
        raise PhysicsError("no bone %r" % parent)
    count = max(1, int(count))
    d = Vector(direction)
    if tip is not None:
        d = Vector(tip) - (Vector(start) if start is not None else rig.frame_of(pb).translation)
    d = d.normalized() if d.length > 1e-8 else Vector((0.0, 0.0, -1.0))
    p0 = Vector(start) if start is not None else rig.frame_of(pb).translation + d * 0.04
    if tip is not None:
        length = (Vector(tip) - p0).length / count
    elif length is None:
        length = chain_length(kind, model_height(arm, meshes)) / count
    length = max(length, rig.MIN_LEN)
    used = {rig.s2_name(b).lower() for b in arm.data.bones} | {b.name.lower() for b in arm.data.bones}
    base = P.ascii_name(name or "%s_%s" % (kind, rig.s2_name(pb)), None, fallback=kind)
    side = ""
    if len(base) > 2 and base[-2:] in ("_L", "_R"):
        base, side = base[:-2], base[-2:]
    names = [P.ascii_name("%s_%d%s" % (base, k, side), used) for k in range(count)]
    names.append(P.ascii_name("%s_end%s" % (base, side), used))
    pts = [p0 + d * (length * k) for k in range(count + 1)]
    made = []
    with rig.edit_mode(arm) as ebs:
        prev = ebs.get(parent)
        for k, nm in enumerate(names):
            aim = pts[k] + d * length
            frame = _joint_frame(pts[k], aim)
            off = rig.aim_offset(frame, aim)
            eb = ebs.new(nm)
            eb.length = length
            eb.matrix = rig.bone_matrix(frame, off)
            eb.length = length if k < count else length * 0.5
            eb.use_connect = False
            eb.parent = prev
            eb.use_deform = k < count
            eb[rig.PROP_NAME] = nm
            rig.set_offset(eb, off)
            eb[PROP_EXTRA] = 1
            eb[PROP_CHAIN] = names[0]
            eb[PROP_KIND] = kind
            eb[PROP_SIM] = 0 if k == 0 else 1
            eb[PROP_END] = 1 if k == count else 0
            eb[PROP_SRC] = ""
            prev = eb
            made.append(eb.name)
    _finish_new_bones(arm, made)
    for m in (meshes or []):
        for nm in made[:-1]:
            if nm not in m.vertex_groups:
                m.vertex_groups.new(name=nm)
    return made


def smooth_weights(arm, meshes, kinds=P.SHEET_KINDS, iterations=2, strength=0.5, bones=None, max_influences=4):
    """Blend the weights of the vertices skinned to physics bones with their neighbours', so a skirt or coat
    bends as one surface instead of one rigid strip per chain.  ``kinds``: which chains (default: the sheet-like
    ones); ``bones``: limit to these bone names instead.  Returns the number of vertices changed."""
    if bones is not None:
        names = set(bones)
    else:
        names = {b.name for b in arm.data.bones if b.get(PROP_CHAIN) and b.get(PROP_KIND) in kinds}
    if not names or iterations < 1:
        return 0
    total = 0
    for m in meshes:
        idx = {g.index for g in m.vertex_groups if g.name in names}
        if not idx:
            continue
        ids = [v.index for v in m.data.vertices if any(g.group in idx and g.weight > 0.0 for g in v.groups)]
        if ids:
            total += skin_tools.smooth_weights(m, ids, iterations, strength, max_influences)
    return total


# --------------------------------------------------------------------------- collision capsules
def body_capsules(fit_arm, meshes, bones=CAPSULE_BONES, percentile=0.6):
    """Capsules around limbs of the bound model, for the cloth to rest on: ``[(bone s2 name, point0, point1,
    radius0, radius1)]`` in the bone's local Source space (inches).  A limb runs from its joint to its first hero
    child joint; the radius is how far the vertices skinned to it sit from that line (measured away from the
    joints themselves, where hips and knees bulge)."""
    by_s2 = {rig.s2_name(b): b for b in fit_arm.data.bones}
    out = []
    for s2 in bones:
        b = by_s2.get(s2)
        if b is None:
            continue
        kids = [c for c in b.children if not is_extra(c) and (rig.frame_of(c).translation -
                                                               rig.frame_of(b).translation).length > 0.05]
        if not kids:
            continue
        fa = rig.frame_of(b)
        a = fa.translation
        c = max(kids, key=lambda k: len(k.children_recursive))
        e = rig.frame_of(c).translation
        seg = e - a
        near, far = [], []
        for m in meshes:
            vg = m.vertex_groups.get(b.name)
            if vg is None:
                continue
            to_arm = fit_arm.matrix_world.inverted() @ m.matrix_world
            for v in m.data.vertices:
                w = 0.0
                for g in v.groups:
                    if g.group == vg.index:
                        w = g.weight
                        break
                if w < 0.5:
                    continue
                p = to_arm @ v.co
                t = (p - a).dot(seg) / seg.length_squared
                if 0.15 <= t <= 0.9:
                    (near if t < 0.5 else far).append(((a + seg * t) - p).length)
        if len(near) + len(far) < 8:
            continue

        def pick(vals, other):
            vals = sorted(vals) or sorted(other)
            return vals[min(len(vals) - 1, int(len(vals) * percentile))]

        r0, r1 = pick(near, far), pick(far, near)
        # clamp: hips and shoulders bulge well past the limb
        cap = seg.length * 0.22
        r1 = min(r1, cap)
        r0 = min(r0, cap, r1 * 1.3)
        p1 = convert.pos_to_source(fa.inverted() @ e)
        out.append((s2, (0.0, 0.0, 0.0), tuple(round(x, 4) for x in p1), round(r0 * convert.TO_INCH, 4),
                    round(r1 * convert.TO_INCH, 4)))
    return out


LEGS, TORSO, HEAD, ARMS = range(4)            # collision layers


def body_shapes(fit_arm, meshes):
    """Capsules for the chest, hips, head and upper arms of the bound model: ``[(bone s2 name, point0, point1,
    radius0, radius1, layer)]``, in the bone's local Source space (inches).  They stay inside the body: cloth
    should not be pushed away from it."""
    by_s2 = {rig.s2_name(b): b for b in fit_arm.data.bones}
    out = [c + (ARMS,) for c in body_capsules(fit_arm, meshes, ("arm_upper_L", "arm_upper_R"))]
    chest = next((n for n in ("spine_3", "spine_2", "spine_1", "spine_0") if n in by_s2), None)
    spine = [n for n in ("spine_2", "spine_1") if n in by_s2 and n != chest]
    for s2, layer in [(n, TORSO) for n in [chest, "pelvis"] + spine if n in by_s2] + [("head", HEAD)] * ("head" in by_s2):
        bone, pts = by_s2[s2], []
        for m in meshes:
            vg = m.vertex_groups.get(bone.name)
            if vg is None:
                continue
            to_arm = fit_arm.matrix_world.inverted() @ m.matrix_world
            pts += [to_arm @ v.co for v in m.data.vertices
                    if any(g.group == vg.index and g.weight >= 0.5 for g in v.groups)]
        if len(pts) < 12:
            continue

        def spread(k):
            v = sorted(p[k] for p in pts)
            return v[len(v) // 10], v[len(v) - 1 - len(v) // 10]

        (x0, x1), (y0, y1), (z0, z1) = (spread(k) for k in range(3))
        mid = Vector(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
        r = 0.9 * min(x1 - x0, y1 - y0, (z1 - z0) if layer == HEAD else 1e9) / 2
        half = max((x1 - x0) / 2 - r, 0.01) if layer == TORSO else 0.01
        if r <= 0.01:
            continue
        inv = rig.frame_of(bone).inverted()
        p0, p1 = (tuple(round(c, 4) for c in convert.pos_to_source(inv @ (mid + Vector((s * half, 0, 0))))) for s in (-1, 1))
        out.append((s2, p0, p1, round(r * convert.TO_INCH, 4), round(r * convert.TO_INCH, 4), layer))
    return out


def body_hits(fit_arm, shapes, legs=False):
    """``{joint name: which of the four collision layers it uses}`` for every chain.  A joint that rests inside a
    shape doesn't collide with its layer: it would be thrown out of it.  ``legs``: skirts and coats hit the legs."""
    from ..core import cloth_sim
    by_s2 = {rig.s2_name(b): b for b in fit_arm.data.bones}
    placed = []
    for s2, p0, p1, r0, r1, layer in shapes:
        f = rig.frame_of(by_s2[s2])
        placed.append((tuple(convert.pos_to_source(f @ Vector(convert.pos_to_bl(p0)))),
                       tuple(convert.pos_to_source(f @ Vector(convert.pos_to_bl(p1)))), r0, r1, layer))
    out = {}
    for ch in chains_of(fit_arm):
        for j in ch.joints:
            use = [False] * 4
            use[LEGS] = legs and ch.kind in P.COLLIDE_RADIUS
            if ch.kind not in P.JIGGLE_KINDS and ch.kind != "skirt":
                for layer in (TORSO, HEAD, ARMS):
                    near = [cloth_sim.clearance(j.pos, s) for s in placed if s[4] == layer]
                    use[layer] = bool(near) and min(near) > P.HIT_RADIUS
            out[j.name] = tuple(use)
    return out


# --------------------------------------------------------------------------- cloth proxies
def is_proxy(obj) -> bool:
    return bool(obj.get(PROP_PROXY))


def set_proxy(obj, on=True, donors=()):
    """Make ``obj`` a cloth proxy of the swap (or a plain mesh again).  Without weights of its own it takes the
    ones of the closest mesh of ``donors``."""
    if not on:
        if PROP_PROXY in obj:
            del obj[PROP_PROXY]
        obj.display_type = "TEXTURED"
        return
    donors = [d for d in donors if d is not obj and not is_proxy(d) and groups.mesh_armature(d) is not None]
    arm = groups.mesh_armature(donors[0]) if donors else None
    if groups.mesh_armature(obj) is None or not any(g.name in groups.mesh_armature(obj).data.bones
                                                    for g in obj.vertex_groups):
        if arm is None:
            raise PhysicsError("BIND the model first: the proxy takes its weights.")
        maps = {g.name: [next((x.weight for x in v.groups if x.group == g.index), 0.0) for v in obj.data.vertices]
                for g in obj.vertex_groups if g.name.startswith("cloth_")}

        def distance(d):
            pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
            inv = d.matrix_world.inverted()
            return sum((inv @ p - d.closest_point_on_mesh(inv @ p)[1]).length for p in pts)

        skin_tools.transfer_weights_closest(min(donors, key=distance), obj)
        for name, vals in maps.items():
            vg = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
            for i, w in enumerate(vals):
                vg.add([i], w, "REPLACE")
    obj[PROP_PROXY] = 1
    obj.display_type = "WIRE"
    obj.hide_render = True


def _paint_default(mesh, names, chain_of, stiffness, collide, feel=None):
    """Cloth maps for a hand-made proxy whose maps were not all painted: simulate what hangs on physics bones."""
    enable = mesh.vertex_floats.get("cloth_enable")
    if enable is None:
        enable = [1.0 if sum(w for b, w in vw if names[b] in chain_of) >= 0.5 else 0.0 for vw in mesh.weights]
    votes = {}
    for vw in mesh.weights:
        for b, w in vw:
            if names[b] in chain_of:
                k = chain_of[names[b]].kind
                votes[k] = votes.get(k, 0.0) + w
    kind = max(votes, key=votes.get) if votes else "skirt"
    maps = CP.cloth_maps(kind, stiffness.get(kind, 1.0), collide, (feel or {}).get(kind))
    zs = [p[2] for p, e in zip(mesh.positions, enable) if e > 0.0] or [0.0]
    top, span = max(zs), max(max(zs) - min(zs), 1e-6)
    made = {k: [] for k in CP.FIXED}
    for p, e in zip(mesh.positions, enable):
        vals = maps((top - p[2]) / span, top - p[2]) if e > 0.0 else CP.FIXED
        for k in made:
            made[k].append(vals[k])
    made["cloth_enable"] = enable
    made.update(mesh.vertex_floats)
    mesh.vertex_floats = made


def cloth_proxies(scene, fit_arm, own=(), generate=True, stiffness=None, collide=False, feel=None):
    """``[(proxy mesh, names of the chains it replaces, back_solve)]`` for the exported ``scene``.  ``own``: the
    hand-made proxies (exported like the model's meshes); ``generate``: make one of every other skirt or coat."""
    chains = chains_of(fit_arm)
    names = [b.name for b in scene.skeleton.bones]
    chain_of = {j.name: c for c in chains for j in c.joints if not j.end}
    out, done = [], set()
    for mesh in own:
        _paint_default(mesh, names, chain_of, stiffness or {}, collide, feel)
        driven = {chain_of[names[b]].name for e, vw in zip(mesh.vertex_floats["cloth_enable"], mesh.weights)
                  for b, w in vw if e > 0.0 and w >= 0.05 and names[b] in chain_of}
        CP.finish(mesh)
        if driven:
            CP.free_body(mesh, {i for i, n in enumerate(names) if n in chain_of})
        out.append((mesh, sorted(driven), bool(driven)))
        done |= driven
    if generate:
        rest = [c for c in chains if c.name not in done]
        out += [(m, n, True) for m, n in CP.build(rest, scene.skeleton, stiffness, collide, feel)]
    return out


# --------------------------------------------------------------------------- vmdl
def write_vmdl(doc, fit_arm, meshes=None, jiggle_mode="chain", stiffness=None, capsules=False, log=None,
               twins=None, proxied=(), wide=False, feel=None, body=False, wind=0.0):
    """Write the chains stored on ``fit_arm`` into a hero vmdl document: one ``ClothChain`` per chain
    (``jiggle_mode="jiggle"`` writes ``JiggleBone`` nodes for the jiggle kinds instead).  ``capsules`` also writes
    collision capsules around the model's legs (replacing the hero's own, which fit the hero) and lets skirts
    and coats collide with them.  ``twins``: ``core.proportions`` twins, when the model keeps its proportions.  ``stiffness``: {kind: multiplier}.  ``proxied``: chains left out because a
    cloth proxy drives their bones; ``wide``: give tails, ribbons and accessories a width; ``feel``: {kind: see
    ``core.physics.preset``}; ``body``: hair and capes collide with the body; ``wind``: miles per hour.  Returns dict(chains, jiggle,
    capsules, bones)."""
    from ..core.pipeline import vmdl
    stiffness = stiffness or {}
    res = {"chains": 0, "jiggle": 0, "capsules": 0, "bones": 0}
    chains = chains_of(fit_arm)
    shapes = body_shapes(fit_arm, meshes) if body and meshes and chains else []
    hits = body_hits(fit_arm, shapes, capsules) if shapes else None
    for ch in chains:
        real = [j for j in ch.joints if not j.end]
        res["bones"] += len(ch.joints)
        k = stiffness.get(ch.kind, 1.0)
        if ch.name in proxied:
            continue
        if jiggle_mode == "jiggle" and ch.kind in P.JIGGLE_KINDS and len(real) == 1:
            tip = ch.joints[1].pos if len(ch.joints) > 1 else ch.joints[0].pos
            ln = sum((a - b) ** 2 for a, b in zip(tip, ch.joints[0].pos)) ** 0.5
            vmdl.add_jiggle_bone(doc, ch.joints[0].name, P.jiggle_params(ln, k))
            res["jiggle"] += 1
            continue
        vmdl.add_cloth_chain(doc, ch.name, P.joint_params(ch, 1.0, k, collide=capsules, wide=wide,
                                                             feel=(feel or {}).get(ch.kind), hits=hits,
                                                             wind=wind > 0.0))
        res["chains"] += 1
    if wind > 0.0 and chains:
        vmdl.add_wind(doc, wind)
    if capsules and chains and meshes:
        by_source = {t.source: t for t in (twins or [])}
        for s2, p0, p1, r0, r1 in body_capsules(fit_arm, meshes):
            bone = s2
            t = by_source.get(s2)
            if t is not None:
                # the limb follows its twin: express the segment in the twin's frame
                kid = next((c for c in fit_arm.data.bones if rig.s2_name(c) == s2), None)
                child = next((by_source[rig.s2_name(c)] for c in (kid.children if kid else [])
                              if rig.s2_name(c) in by_source and not is_extra(c)), None)
                if child is None:
                    continue
                d = tuple(a - b for a, b in zip(child.position, t.position))
                p1 = S.quat_rotate(S.quat_conj(t.rotation), d)
                bone = t.name
            p0 = tuple(c * 0.1 for c in p1)
            vmdl.add_cloth_capsule(doc, "%s_clothCapsule" % s2, bone, p0, p1, r0, r1,
                                   (True, False, False, False) if shapes else (True,) * 4)
            res["capsules"] += 1
    by_source = {t.source: t.name for t in (twins or [])}
    for s2, p0, p1, r0, r1, layer in shapes:
        vmdl.add_cloth_capsule(doc, "%s_bodyCapsule" % s2, by_source.get(s2, s2), p0, p1, r0, r1,
                               [k == layer for k in range(4)])
        res["capsules"] += 1
    if log:
        log("physics: %d cloth chain(s), %d jiggle bone(s), %d collision capsule(s), %d extra bones" % (
            res["chains"], res["jiggle"], res["capsules"], res["bones"]))
    return res
