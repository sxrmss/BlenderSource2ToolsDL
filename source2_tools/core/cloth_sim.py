"""Deadlock's cloth solver (pure python), for the physics preview: what one game tick does to a chain.

Position Verlet without a velocity of its own, so every constraint also pushes the node; the pull to the animation
is a fraction per step, which is why it only looks right at the game's ``RATE``.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from . import scene as S
from .cloth_model import compile_cloth, node_base_rotation

__all__ = ["RATE", "ClothSim", "clearance", "lerp_pose"]

RATE = 64                                              # steps a second
Pose = Tuple[tuple, tuple]                             # (position, rotation)


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _len(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _len(a) or 1.0
    return (a[0] / n, a[1] / n, a[2] / n)


def _toward(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def _arc(a, b):
    """Shortest rotation between two unit vectors."""
    w = 1.0 + _dot(a, b)
    if w < 1e-6:                                       # opposite: any perpendicular axis
        axis = (0.0, -a[2], a[1]) if abs(a[0]) < 0.9 else (-a[1], a[0], 0.0)
        return S.quat_normalize(axis + (0.0,))
    return S.quat_normalize((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0], w))


def _nlerp(a, b, t):
    if sum(x * y for x, y in zip(a, b)) < 0.0:
        b = tuple(-x for x in b)
    return S.quat_normalize(_toward(a, b, t))


def lerp_pose(a: Pose, b: Pose, t: float) -> Pose:
    return _toward(a[0], b[0], t), _nlerp(a[1], b[1], t)


class ClothSim(object):
    """``chains`` as for ``cloth_model.compile_cloth``.  A pose is ``[[(position, rotation) per joint] per chain]``.
    ``capsules``: ``[(p0, p1, r0, r1, collision layers as bits)]``, placed anew for every step."""

    def __init__(self, chains: Sequence[List[dict]], params=None, defaults=None):
        self.chains = chains
        self.cloth = c = compile_cloth(chains, params, defaults)
        self.nodes = c["nodes"]
        self.rest = [n["pos"] for n in self.nodes]
        self.offset = []
        for n in self.nodes:
            j = chains[n["joint"][0]][n["joint"][1]]
            self.offset.append(S.quat_rotate(S.quat_conj(j["rot"]), _sub(n["pos"], j["pos"])))
        self.fixed = [i for i, n in enumerate(self.nodes) if n["static"]]
        self.free = [i for i, n in enumerate(self.nodes) if not n["static"] and not n["driven"]]
        loose = set(self.free)
        self.strays = [s for s in c["strays"] if s[0] in loose]
        self.hits = [i for i in self.free if self.nodes[i]["layers"]]
        self.pos: List[tuple] = []
        self.prev: List[tuple] = []

    def goals(self, pose):
        out = []
        for n, off in zip(self.nodes, self.offset):
            p, q = pose[n["joint"][0]][n["joint"][1]]
            out.append(_add(p, S.quat_rotate(q, off)))
        return out

    def reset(self, pose) -> None:
        self.pos = self.goals(pose)
        self.prev = list(self.pos)

    def step(self, pose, capsules=()) -> None:
        pos, prev, nodes, goal = self.pos, self.prev, self.nodes, self.goals(pose)
        dt2 = 1.0 / (RATE * RATE)
        for i in self.fixed:
            prev[i], pos[i] = pos[i], goal[i]
        for i in self.free:
            p, o = pos[i], prev[i]
            prev[i] = p
            pos[i] = (2 * p[0] - o[0], 2 * p[1] - o[1], 2 * p[2] - o[2] - dt2 * nodes[i]["gravity"])
        for a, b, longest, shortest, w, relax in self.cloth["rods"]:
            pa, pb = pos[a], pos[b]
            d = _sub(pb, pa)
            length = max(_len(d), 3e-5)
            k = (min(max(length, shortest), longest) / length - 1.0) * relax
            if k:
                ka, kb = -w * k, (1.0 - w) * k
                pos[a] = (pa[0] + ka * d[0], pa[1] + ka * d[1], pa[2] + ka * d[2])
                pos[b] = (pb[0] + kb * d[0], pb[1] + kb * d[1], pb[2] + kb * d[2])
        for i, limit, relax in self.strays:
            d = _sub(pos[i], goal[i])
            length = _len(d)
            if length > limit:
                k = (limit / length - 1.0) * relax
                pos[i] = _add(pos[i], (d[0] * k, d[1] * k, d[2] * k))
        for i in self.free:
            f, v = min(nodes[i]["force"], 1.0), nodes[i]["vertex"]
            if f > 0.9999:
                pos[i] = prev[i] = goal[i]
                continue
            p = pos[i] = _toward(pos[i], goal[i], f)
            prev[i] = _toward(p, prev[i], 1.0 - v)
        for shape in capsules:
            for i in self.hits:
                if nodes[i]["layers"] & shape[4]:
                    pos[i] = _push_out(pos[i], nodes[i]["collision_radius"], shape)

    def bones(self, pose) -> List[List[Pose]]:
        """Where the simulation puts every joint; ``pose`` is the animation's."""
        out = [list(c) for c in pose]
        pos, nodes = self.pos, self.nodes

        def joint(i):
            return nodes[i]["joint"]

        def place(i, p=None, q=None):
            c, j = joint(i)
            old = out[c][j]
            out[c][j] = (old[0] if p is None else p, old[1] if q is None else q)

        for b in self.cloth["node_bases"]:
            place(b["node"], None if nodes[b["node"]]["driven"] else pos[b["node"]],
                  S.quat_normalize(node_base_rotation(b, pos)))
        for i in self.free:                            # bare tips no twist or base names
            place(i, pos[i]) if not nodes[i]["name"].startswith("$") else None
        for o, e, twist, swing in self.cloth["twists"]:
            (co, jo), (ce, je) = joint(o), joint(e)
            ro, re = self.chains[co][jo]["rot"], self.chains[ce][je]["rot"]
            mine = out[co][jo][1]
            pred = S.quat_mul(S.quat_mul(out[ce][je][1], S.quat_conj(re)), ro)
            a = S.quat_rotate(S.quat_conj(ro), _unit(_sub(self.rest[e], self.rest[o])))
            b = S.quat_rotate(S.quat_conj(pred), _unit(_sub(pos[e], pos[o])))
            full = S.quat_mul(pred, _arc(a, b))
            if sum(x * y for x, y in zip(full, mine)) < 0.0:
                full = tuple(-x for x in full)
            if twist + swing >= 2.0:
                q = full
            elif twist == swing:
                q = _toward(mine, full, twist)
            else:
                turn = S.quat_mul(S.quat_conj(mine), full)
                k = _dot(turn, a)
                about = (a[0] * k, a[1] * k, a[2] * k, turn[3])
                about = S.quat_normalize(about) if sum(x * x for x in about) > 1e-12 else (0.0, 0.0, 0.0, 1.0)
                one = (0.0, 0.0, 0.0, 1.0)
                q = S.quat_mul(S.quat_mul(mine, _nlerp(one, S.quat_mul(turn, S.quat_conj(about)), swing)),
                               _nlerp(one, about, twist))
            place(o, pos[o], S.quat_normalize(q))
        for bone, target, off in self.cloth["reverse_offsets"]:
            c, j = joint(bone)
            place(bone, _sub(pos[target], S.quat_rotate(out[c][j][1], off)))
        return out


def clearance(p, capsule) -> float:
    """Distance from ``p`` to the surface of a capsule (negative inside)."""
    c, r = _nearest(p, capsule)
    return _len(_sub(p, c)) - r


def _push_out(p, radius, capsule):
    c, r = _nearest(p, capsule)
    d = _sub(p, c)
    n, reach = _len(d), r + radius
    if n >= reach:
        return p
    return _add(c, tuple(x * reach / n for x in d)) if n > 1e-5 else _add(p, (0.0, 0.0, reach))


def _nearest(p, capsule):
    """(centre, radius) of the sphere of a capsule that ``p`` is up against."""
    c0, c1, r0, r1 = capsule[:4]
    d = _sub(c1, c0)
    length = _len(d)
    if length - (r1 - r0) <= 0.5:
        c, r = c1, r1
    else:
        a = _unit(d)
        q = _sub(p, c0)
        along = _dot(q, a)
        side = _len(_sub(q, (a[0] * along, a[1] * along, a[2] * along)))
        t = min(max((along + (r1 - r0) / length * side) / length, 0.0), 1.0)
        c, r = _toward(c0, c1, t), r0 + (r1 - r0) * t
    return c, r
