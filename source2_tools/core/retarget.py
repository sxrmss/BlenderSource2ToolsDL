"""Turn an animation made for the custom model into one for the hero's skeleton (pure python, Source space).

In game a part of the model turns with the hero bone it is bound to.  So each hero bone gets its rest rotation on
the fitted skeleton, turned the way the model's own bone turned from its rest; bone lengths stay the hero's.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from . import scene as S
from .formats.gltf import NamedAnimation

__all__ = ["retarget", "loop"]

Pose = Dict[str, Tuple[tuple, tuple]]          # {bone: (position, rotation)} in world space


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def retarget(rest: Pose, frames: Sequence[Pose], bone_map: Dict[str, str], fit: S.Skeleton, hero: S.Skeleton,
             base: NamedAnimation, scale: float = 1.0, turn: tuple = (0.0, 0.0, 0.0, 1.0), fps: float = 30.0,
             root: str = "pelvis", hide: Sequence[str] = (), yaw: float = 0.0) -> NamedAnimation:
    """``rest`` / ``frames``: the model's own bones at rest and in each frame of its animation, all facing the same
    way.  ``bone_map``: {model bone: hero bone}; ``fit`` / ``hero``: the fitted and the hero's own skeleton.
    ``base``: the hero's clip it stands in for (bones it doesn't move are taken from there).  ``scale`` and
    ``turn``: how the model was sized and turned to fit the hero.  ``hide``: bones put out of sight with everything
    on them (a weapon the new animation doesn't hold).  ``yaw``: degrees to turn the whole animation to the left.
    """
    fit_w = dict(zip((b.name.lower() for b in fit.bones), fit.world_transforms()))
    hero_w = dict(zip((b.name.lower() for b in hero.bones), hero.world_transforms()))
    source = {h.lower(): s for s, h in bone_map.items() if s in rest}
    names = [n.lower() for n in base.bones]
    r = names.index(root.lower())
    below = [False] * len(names)
    for i, p in enumerate(base.parents):
        below[i] = i == r or (p >= 0 and below[p])
    back = S.quat_conj(turn)
    half = math.radians(yaw) * 0.5
    face = (0.0, 0.0, math.sin(half), math.cos(half))
    hidden = {h.lower() for h in hide}
    out = NamedAnimation(name=base.name, fps=fps, bones=list(base.bones), parents=list(base.parents))
    # the model dances around the spot where the hero stands
    root_src = source[root.lower()]
    mid = [sum(f[root_src][0][k] for f in frames) / len(frames) for k in (0, 1)]
    start = rest[root_src][0]

    def placed(f):
        p = f[root_src][0]
        move = S.quat_rotate(S.quat_mul(face, turn), (p[0] - mid[0], p[1] - mid[1], p[2] - start[2]))
        return _add(hero_w[root.lower()][0], tuple(c * scale for c in move))

    n = len(frames)
    for k, f in enumerate(frames):
        spun = {}
        for h, s in source.items():
            d = S.quat_mul(f[s][1], S.quat_conj(rest[s][1]))
            spun[h] = S.quat_normalize(S.quat_mul(face, S.quat_mul(turn, S.quat_mul(d, back))))
        old = base.frames[min(int(k * len(base.frames) / n), len(base.frames) - 1)].transforms
        fr = S.AnimFrame()
        world: List[tuple] = []
        delta: List[tuple] = []
        for i, nm in enumerate(names):
            pos, rot = old.get(i, ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
            p = base.parents[i]
            pp, pq = world[p] if p >= 0 else ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
            inv = S.quat_conj(pq)
            d = (0.0, 0.0, 0.0, 1.0)
            if below[i] and nm in fit_w:
                d = spun.get(nm) or (delta[p] if p >= 0 and below[p] else d)
                rot = S.quat_normalize(S.quat_mul(inv, S.quat_mul(d, fit_w[nm][1])))
                if i == r:
                    pos = S.quat_rotate(inv, _sub(placed(f), pp))
            if nm in hidden:
                pos = S.quat_rotate(inv, _sub((0.0, 0.0, -400.0), pp))
            fr.transforms[i] = (tuple(pos), rot)
            world.append((_add(pp, S.quat_rotate(pq, pos)), S.quat_normalize(S.quat_mul(pq, rot))))
            delta.append(d)
        out.frames.append(fr)
    out.duration = (n - 1) / float(fps)
    return out


def loop(anim: NamedAnimation, seconds: float = 0.4) -> None:
    """Blend the end of ``anim`` into its start, so it repeats without a jump."""
    from .formats.gltf import _slerp
    m = min(int(round(seconds * anim.fps)), len(anim.frames) - 1)
    first = anim.frames[0].transforms
    for k in range(m):
        u = (k + 1) / float(m)
        u = u * u * (3.0 - 2.0 * u)
        f = anim.frames[len(anim.frames) - m + k]
        for i, (p, q) in f.transforms.items():
            p0, q0 = first[i]
            f.transforms[i] = (tuple(a + (b - a) * u for a, b in zip(p, p0)), S.quat_normalize(_slerp(q, q0, u)))
