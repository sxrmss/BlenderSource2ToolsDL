"""Keep a swapped model's own proportions in game (pure python).

Deadlock's animations place every hero bone at the hero's bone lengths, so a mesh skinned to the hero's bones takes
the hero's proportions.  ``keep_proportions`` moves the skin onto TWIN bones instead: one twin per hero bone the
mesh uses, chained with the model's own bone lengths.  Each twin copies the world orientation of its hero bone
through a ModelDoc orient constraint, so the body follows the hero's animation while keeping its shape.

The exported scene is rewritten so that its bind pose is the hero's bind pose: hero bones at the hero's
transforms, twins at the hero's orientations but the model's lengths, the mesh re-posed to match.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

from . import scene as S

__all__ = ["TWIN_SUFFIX", "Twin", "keep_proportions"]

TWIN_SUFFIX = "_fit"
_FEET = ("ankle_l", "ankle_r")


class Twin(object):
    """A twin bone: ``name`` copies the orientation of hero bone ``source``; ``position`` / ``rotation`` are its
    model-space bind transform."""

    __slots__ = ("name", "source", "position", "rotation")

    def __init__(self, name, source, position, rotation):
        self.name = name
        self.source = source
        self.position = position
        self.rotation = rotation


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _local(parent_world, world):
    pp, pq = parent_world
    inv = S.quat_conj(pq)
    return S.quat_rotate(inv, _sub(world[0], pp)), S.quat_normalize(S.quat_mul(inv, world[1]))


def keep_proportions(scene: S.Scene, hero: S.Skeleton, extra: Iterable[str] = (), root: str = "pelvis",
                     ground: bool = True, native_cloth: Iterable[str] = ()) -> List[Twin]:
    """Rewrite ``scene`` (meshes skinned to a fitted copy of the hero skeleton) IN PLACE as described above.

    ``hero``: the hero's own skeleton (same bone names).  ``extra``: names of bones that are not hero bones
    (physics bones); they stay rigid with the bone they hang from.  Only bones at or below ``root`` get twins.
    ``ground``: shift the body so the ankles keep the hero's height (feet stay on the floor).
    Returns the twins, parents first ([] when there is nothing to do).
    """
    sk = scene.skeleton
    n = len(sk.bones)
    names = [b.name for b in sk.bones]
    extra = {e.lower() for e in extra}
    is_extra = [nm.lower() in extra for nm in names]
    cloth = {name.lower() for name in native_cloth}
    hero_idx = {b.name.lower(): i for i, b in enumerate(hero.bones)}
    r = sk.index(root)
    if r < 0 or root.lower() not in hero_idx:
        return []
    fit_w = sk.world_transforms()
    hero_w = hero.world_transforms()

    below = [False] * n
    for i, b in enumerate(sk.bones):
        below[i] = i == r or (b.parent >= 0 and below[b.parent])
    used = [False] * n
    for m in scene.meshes:
        for vw in m.weights:
            for bi, w in vw:
                if w > 0.0:
                    used[bi] = True
    for i in range(n):
        if is_extra[i]:
            used[i] = True
    needed = [False] * n
    for i in reversed(range(n)):
        if below[i] and (used[i] or needed[i]):
            needed[i] = True
            p = sk.bones[i].parent
            if p >= 0 and below[p]:
                needed[p] = True
    twin_of = [i for i in range(n) if needed[i] and not is_extra[i] and names[i].lower() in hero_idx
               and names[i].lower() not in cloth]
    if not twin_of:
        return []

    def hero_world(i):
        return hero_w[hero_idx[names[i].lower()]]

    # bind pose of the twins: the hero's orientations, the model's own lengths
    pos: Dict[int, tuple] = {}
    delta: Dict[int, tuple] = {}          # rotation taking the fitted frame of a bone to its hero frame
    for i in twin_of:
        fp, fq = fit_w[i]
        _hp, hq = hero_world(i)
        delta[i] = S.quat_normalize(S.quat_mul(hq, S.quat_conj(fq)))
        p = sk.bones[i].parent
        if i == r or p not in pos:
            pos[i] = hero_world(i)[0]
        else:
            pos[i] = _add(pos[p], S.quat_rotate(delta[p], _sub(fp, fit_w[p][0])))
    if ground:
        lifts = []
        for i in twin_of:
            if names[i].lower() in _FEET:
                lifts.append(hero_world(i)[0][2] - pos[i][2])
        if lifts:
            dz = sum(lifts) / len(lifts)
            for i in twin_of:
                pos[i] = (pos[i][0], pos[i][1], pos[i][2] + dz)

    # rigid transform of everything skinned to each bone: p -> q * p + t
    xf: Dict[int, tuple] = {}
    for i in twin_of:
        q = delta[i]
        xf[i] = (q, _sub(pos[i], S.quat_rotate(q, fit_w[i][0])))
    for i in range(n):
        if is_extra[i] or names[i].lower() in cloth:
            a = sk.bones[i].parent
            while a >= 0 and a not in xf:
                a = sk.bones[a].parent
            if a >= 0:
                xf[i] = xf[a]

    for m in scene.meshes:
        if not m.weights:
            continue
        rot_of = []
        out = []
        for p, vw in zip(m.positions, m.weights):
            acc = [0.0, 0.0, 0.0]
            qa = [0.0, 0.0, 0.0, 0.0]
            tot = 0.0
            for bi, w in vw:
                t = xf.get(bi)
                if t is None:
                    np_, q = p, (0.0, 0.0, 0.0, 1.0)
                else:
                    q = t[0]
                    np_ = _add(S.quat_rotate(q, p), t[1])
                acc[0] += np_[0] * w
                acc[1] += np_[1] * w
                acc[2] += np_[2] * w
                s = -1.0 if (qa[0] * q[0] + qa[1] * q[1] + qa[2] * q[2] + qa[3] * q[3]) < 0.0 else 1.0
                for k in range(4):
                    qa[k] += q[k] * w * s
                tot += w
            if tot > 0.0:
                out.append((acc[0] / tot, acc[1] / tot, acc[2] / tot))
                rot_of.append(S.quat_normalize(tuple(qa)))
            else:
                out.append(p)
                rot_of.append((0.0, 0.0, 0.0, 1.0))
        m.positions = out
        if m.normals:
            normals = []
            k = 0
            for f in m.faces:
                for v in f:
                    normals.append(S.quat_rotate(rot_of[v], m.normals[k]))
                    k += 1
            m.normals = normals

    # new skeleton: the hero's bones as the hero has them, then the twins, then the extra bones
    taken = {nm.lower() for nm in names}
    twin_name: Dict[int, str] = {}
    for i in twin_of:
        nm, k = names[i] + TWIN_SUFFIX, 1
        while nm.lower() in taken:
            k += 1
            nm = "%s%s%d" % (names[i], TWIN_SUFFIX, k)
        taken.add(nm.lower())
        twin_name[i] = nm

    bones: List[S.Bone] = []
    world: List[tuple] = []
    new_index: Dict[int, int] = {}        # old bone -> the bone its weights go to
    keep_index: Dict[int, int] = {}       # old hero bone -> itself in the new skeleton
    for i in range(n):
        if is_extra[i]:
            continue
        b = sk.bones[i]
        hi = hero_idx.get(names[i].lower())
        w = hero_w[hi] if hi is not None else fit_w[i]
        parent = keep_index.get(b.parent, -1)
        loc = _local(world[parent], w) if parent >= 0 else w
        keep_index[i] = len(bones)
        new_index[i] = len(bones)
        bones.append(S.Bone(names[i], parent, loc[0], loc[1]))
        world.append(w)
    twins: List[Twin] = []
    twin_index: Dict[int, int] = {}
    for i in twin_of:
        p = sk.bones[i].parent
        parent = twin_index[p] if p in twin_index else keep_index[i]
        w = (pos[i], hero_world(i)[1])
        loc = _local(world[parent], w)
        twin_index[i] = len(bones)
        new_index[i] = len(bones)
        bones.append(S.Bone(twin_name[i], parent, loc[0], loc[1]))
        world.append(w)
        twins.append(Twin(twin_name[i], names[i], w[0], w[1]))
    for i in range(n):
        if not is_extra[i]:
            continue
        p = sk.bones[i].parent
        t = xf.get(i)
        fp, fq = fit_w[i]
        w = (_add(S.quat_rotate(t[0], fp), t[1]), S.quat_normalize(S.quat_mul(t[0], fq))) if t else (fp, fq)
        if p in twin_index:
            parent = twin_index[p]
        else:
            parent = new_index.get(p, -1)
        loc = _local(world[parent], w) if parent >= 0 else w
        new_index[i] = len(bones)
        bones.append(S.Bone(names[i], parent, loc[0], loc[1]))
        world.append(w)

    for m in scene.meshes:
        m.weights = [[(new_index[bi], w) for bi, w in vw] for vw in m.weights]
        if m.parent_bone >= 0:
            m.parent_bone = new_index.get(m.parent_bone, -1)
    scene.skeleton = S.Skeleton(bones)
    return twins
