"""What Build looks over before the mod goes into the game (pure python): mistakes that compile fine.

Every check returns sentences for the user; an empty list means nothing was found.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence

from . import scene as S

__all__ = ["check_clip", "check_model", "pick_idle", "pose_worlds"]

_FINGERS = ("index", "middle", "ring", "pinky")


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _median(values):
    v = sorted(values)
    return v[len(v) // 2]


def pose_worlds(bones, parents, transforms):
    """World (position, rotation) of every bone from its local ``{index: (position, rotation)}``."""
    out = []
    for i, p in enumerate(parents):
        pos, rot = transforms.get(i, ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
        if p >= 0:
            pp, pq = out[p]
            pos = tuple(a + b for a, b in zip(pp, S.quat_rotate(pq, pos)))
            rot = S.quat_normalize(S.quat_mul(pq, rot))
        out.append((pos, rot))
    return out


# --------------------------------------------------------------------------- animations
def _stance(anim):
    """How a clip stands: (how upright 0..1, median hips position, facing in degrees, how steady that is 0..1)."""
    index = {b.lower(): i for i, b in enumerate(anim.bones)}
    need = [index.get(n) for n in ("pelvis", "head", "leg_upper_l", "leg_upper_r")]
    if None in need or not anim.frames:
        return None
    ups, hips, fx, fy = [], [], 0.0, 0.0
    for fr in anim.frames[::max(1, len(anim.frames) // 60)]:
        w = pose_worlds(anim.bones, anim.parents, fr.transforms)
        pelvis, head, left, right = (w[i][0] for i in need)
        spine, across = _sub(head, pelvis), _sub(left, right)
        ups.append(spine[2] / (math.hypot(*spine) or 1.0))
        hips.append(pelvis)
        n = math.hypot(across[0], across[1])
        if n > 1e-3:
            fx, fy = fx + across[1] / n, fy - across[0] / n
    return (_median(ups), tuple(_median(h[k] for h in hips) for k in range(3)),
            math.degrees(math.atan2(fy, fx)), math.hypot(fx, fy) / len(ups))


def check_clip(name: str, made, original) -> List[str]:
    """Compare a rebuilt clip with the game's: it has to stand where, and face the way, the original did."""
    a, b = _stance(original), _stance(made)
    if a is None or b is None:
        return []
    out = []
    if a[0] > 0.7 and b[0] < 0.3:
        return ["%s: the character lies down, where the game's animation stands." % name]
    far = math.hypot(a[1][0] - b[1][0], a[1][1] - b[1][1])
    if far > 60.0:
        out.append("%s: the character is %d inches away from where the game's animation puts it." % (name, far))
    if a[0] > 0.7 and abs(b[1][2] - a[1][2]) > max(15.0, 0.35 * abs(a[1][2])):
        out.append("%s: the hips are %d inches too %s." % (name, abs(b[1][2] - a[1][2]),
                                                           "high" if b[1][2] > a[1][2] else "low"))
    off = (b[2] - a[2] + 180.0) % 360.0 - 180.0
    if min(a[3], b[3]) > 0.7 and abs(off) > 100.0:
        out.append("%s: the character faces the other way (turned %d degrees from the game's)." % (name, abs(off)))
    return out


def pick_idle(names: Iterable[str]) -> str:
    """The clip to try a model on: the hero standing still ("" without one)."""
    skip = ("crouch", "aim", "reload", "climb", "dmx/", "add", "look", "lean", "eye", "ui_")
    idles = [n for n in names if "idle" in n.lower() and not any(s in n.lower() for s in skip)]
    return min(idles, key=lambda n: ("stand_idle" not in n, len(n), n), default="")


# --------------------------------------------------------------------------- model
def _pose(scene: S.Scene, twins, anim):
    """The pose of the scene's bones in the first frame of ``anim``; ``twins`` turn with their hero bones."""
    clip = dict(zip((b.lower() for b in anim.bones), pose_worlds(anim.bones, anim.parents, anim.frames[0].transforms)))
    source = {t.name: t.source.lower() for t in twins}
    out = []
    for b in scene.skeleton.bones:
        pos, rot = b.position, b.rotation
        if b.parent >= 0:
            pp, pq = out[b.parent]
            pos = tuple(x + y for x, y in zip(pp, S.quat_rotate(pq, pos)))
            rot = S.quat_normalize(S.quat_mul(pq, rot))
        if b.name.lower() in clip:
            pos, rot = clip[b.name.lower()]
        elif source.get(b.name) in clip:
            rot = clip[source[b.name]][1]
        out.append((pos, rot))
    return out


def _torn(scene, pose) -> Dict[str, int]:
    """{bone: edges the pose pulls apart}."""
    bind = scene.skeleton.world_transforms()
    move = []
    for (bp, bq), (p, q) in zip(bind, pose):
        r = S.quat_mul(q, S.quat_conj(bq))
        move.append((r, tuple(x - y for x, y in zip(p, S.quat_rotate(r, bp)))))
    torn: Dict[str, int] = {}
    for m in scene.meshes:
        moved = []
        for p, vw in zip(m.positions, m.weights):
            acc = [0.0, 0.0, 0.0]
            for b, w in vw:
                r, t = move[b]
                q = S.quat_rotate(r, p)
                for k in range(3):
                    acc[k] += (q[k] + t[k]) * w
            moved.append(acc)
        edges = {(min(a, b), max(a, b)) for f in m.faces for a, b in zip(f, tuple(f[1:]) + (f[0],))}
        for a, b in edges:
            before, after = math.dist(m.positions[a], m.positions[b]), math.dist(moved[a], moved[b])
            if after > 3.5 * before and after - before > 3.0:
                v = max((a, b), key=lambda i: math.dist(moved[i], m.positions[i]))
                name = scene.skeleton.bones[max(m.weights[v], key=lambda t: t[1])[0]].name
                torn[name] = torn.get(name, 0) + 1
    return torn


def check_model(scene: S.Scene, hero: S.Skeleton, twins: Sequence = (), idle=None) -> List[str]:
    """Look over the mesh that is about to be compiled.  ``hero``: the hero's own skeleton; ``twins``: see
    ``core.proportions``; ``idle``: a clip of the hero standing, to try the mesh on."""
    out: List[str] = []
    bones = scene.skeleton.bones
    plain = {t.name: t.source for t in twins}
    count: Dict[int, int] = {}
    for m in scene.meshes:
        for vw in m.weights:
            for b, w in vw:
                if w > 0.05:
                    count[b] = count.get(b, 0) + 1
    used = {plain.get(bones[b].name, bones[b].name).lower() for b in count}

    floor = sum(n for b, n in count.items() if bones[b].parent < 0)
    if floor:
        out.append("%d vertices aren't bound to the body: they will stay on the floor. Bind the model again or "
                   "weight them." % floor)

    hero_at = dict(zip((b.name.lower() for b in hero.bones), (w[0] for w in hero.world_transforms())))
    at = {}
    for b, w in zip(bones, scene.skeleton.world_transforms()):
        at[plain.get(b.name, b.name).lower()] = w[0]
    centre: Dict[str, list] = {}
    for m in scene.meshes:
        for p, vw in zip(m.positions, m.weights):
            if vw:
                n = bones[max(vw, key=lambda t: t[1])[0]].name
                c = centre.setdefault(plain.get(n, n).lower(), [0.0, 0.0, 0.0, 0])
                for k in range(3):
                    c[k] += p[k]
                c[3] += 1
    for pair in (("hand_l", "hand_r"), ("ankle_l", "ankle_r")):
        if all(n in hero_at and n in centre and centre[n][3] > 5 for n in pair):
            l, r = ([x / centre[n][3] for x in centre[n][:3]] for n in pair)
            a, b = _sub(l, r), _sub(hero_at[pair[0]], hero_at[pair[1]])
            if a[0] * b[0] + a[1] * b[1] < 0.0:
                out.append("Left and right are swapped: the model faces backwards. Fit the skeleton again.")
                break

    for side, label in (("l", "left"), ("r", "right")):
        has = [f for f in _FINGERS if "finger_%s_0_%s" % (f, side) in hero_at]
        mine = [f for f in has if any(u.startswith("finger_%s_" % f) and u.endswith("_" + side) for u in used)]
        if len(has) == len(_FINGERS) and 0 < len(mine) < 3:
            out.append("The fingers of the %s hand move together: only the hero's %s finger moves them." % (
                label, " and ".join(mine)))

    if idle is not None and idle.frames:
        torn = _torn(scene, _pose(scene, twins, idle))
        if sum(torn.values()) >= 12:
            worst = sorted(torn, key=torn.get, reverse=True)[:3]
            out.append("The mesh tears apart when the hero moves, around %s: check the weights there." % ", ".join(
                plain.get(n, n) for n in worst))
    return out
