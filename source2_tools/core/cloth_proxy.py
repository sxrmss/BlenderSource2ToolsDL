"""Cloth proxies: a hidden low-poly sheet the cloth solver simulates, which then moves the model's own bones.

Separate chains know nothing of each other, so a skirt made of them splits into strips.  ``build`` joins
neighbouring chains into one mesh (a vertex per joint, plus a column half-way between two chains); ModelDoc
back-solves every joint from the patch of cloth around it.  Pure python, Source space (inches).

Every bone with a share of a simulated vertex is back-solved, so a body bone must never have one: the cloth would
take the body over from the animation.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from . import physics as P
from . import scene as S

__all__ = ["PROXY_KINDS", "cloth_maps", "sheets", "build", "proxy_scene"]

PROXY_KINDS = ("skirt", "coat")
GRAVITY = 360.0              # Deadlock's cloth gravity (inches / s^2)
MAX_GAP = 2.5                # chains further apart than this times the sheet's typical gap are not joined
MAX_TURN = math.radians(120)
PROXY_MATERIAL = "cloth"
LAYERS = tuple("cloth_collision_layer_%d" % k for k in range(4))     # a vertex collides even at radius 0 unless it leaves them
OWN_SHARE = 0.65            # of a row: the bone there, which the solver then keeps on it; the rest is the bone above's


def cloth_maps(kind: str, stiffness: float = 1.0, collide: bool = False, feel=None):
    """``f(t, distance) -> {map: value}`` for a simulated vertex: ``t`` = 0 at the top of the sheet, 1 at the hem;
    ``distance`` from the top in inches."""
    pr = P.preset(kind, collide, feel)

    def at(t, distance):
        goal = (pr["goal"] + (pr["goal_tip"] - pr["goal"]) * t) * stiffness
        return {"cloth_enable": 1.0, "cloth_goal_strength_v2": max(0.0, min(1.0, goal)),
                "cloth_goal_damping": pr["damping"], "cloth_gravity": GRAVITY * pr["gravity"],
                "cloth_friction": pr["friction"], "cloth_collision_radius": pr["radius"],
                "cloth_stray_radius": max(distance * pr["stray"], 0.25),
                **{layer: 1.0 if pr["radius"] and layer == LAYERS[0] else 0.0 for layer in LAYERS}}
    return at


FIXED = {"cloth_enable": 0.0, "cloth_goal_strength_v2": 1.0, "cloth_goal_damping": 0.0, "cloth_gravity": GRAVITY,
         "cloth_friction": 0.0, "cloth_collision_radius": 0.0, "cloth_stray_radius": 0.0,
         **{layer: 0.0 for layer in LAYERS}}
# The top row is simulated but held where the animation puts its bone: a bone on a row that is not simulated
# could not turn.
HELD = dict(FIXED, cloth_enable=1.0, cloth_stray_radius=0.01)


class _Column(object):
    """One chain: ``joints`` = its bone indices top to bottom, ``pos`` their positions."""

    def __init__(self, chain, joints, pos, anchor, center, end):
        self.chain, self.joints, self.pos, self.end = chain, joints, pos, end
        self.anchor, self.center = anchor, center          # the body bone it hangs from, where that bone is

    def weights(self, row):
        if row == 0:
            return {self.joints[0]: 1.0}
        if row == len(self.joints) - 1 and self.end:
            return {self.joints[row - 1]: 1.0}
        return {self.joints[row - 1]: 1.0 - OWN_SHARE, self.joints[row]: OWN_SHARE}


def _columns(chains, skel, world):
    index = {b.name: i for i, b in enumerate(skel.bones)}
    out = []
    for ch in chains:
        if ch.kind not in PROXY_KINDS or len(ch.joints) < 2:
            continue
        parents = [j.parent for j in ch.joints]
        if parents != list(range(-1, len(parents) - 1)):     # forked chains stay chains
            continue
        ids = [index.get(j.name or j.source, -1) for j in ch.joints]
        if min(ids) < 0 or skel.bones[ids[0]].parent < 0:
            continue
        anchor = skel.bones[ids[0]].parent
        out.append(_Column(ch, ids, [world[i][0] for i in ids], anchor, world[anchor][0], ch.joints[-1].end))
    return out


def _gap(a, b):
    n = min(len(a.pos), len(b.pos))
    return sum(math.dist(a.pos[i], b.pos[i]) for i in range(n)) / n


def _links(cols):
    """Pairs (i, j) of neighbouring columns, j counter-clockwise of i around the body.  The closest pairs are
    joined first and a column has one neighbour on each side, so the layers of a double skirt stay apart."""
    cx, cy = (sum(c.center[k] for c in cols) / len(cols) for k in (0, 1))
    mid = [[sum(p[k] for p in c.pos) / len(c.pos) for k in (0, 1)] for c in cols]
    ang = [math.atan2(m[1] - cy, m[0] - cx) for m in mid]

    near = sorted((_gap(a, b), i, j) for i, a in enumerate(cols) for j, b in enumerate(cols)
                  if i != j and 1e-3 < (ang[j] - ang[i]) % (2 * math.pi) < MAX_TURN)
    left, right, pairs = set(), set(), []
    for gap, i, j in near:
        if i in left or j in right or (len(cols) == 2 and pairs):
            continue
        left.add(i)
        right.add(j)
        pairs.append((gap, i, j))
    if not pairs:
        return []
    limit = MAX_GAP * pairs[len(pairs) // 2][0]
    return [(i, j) for gap, i, j in pairs if gap <= limit]


def sheets(chains: Sequence[P.Chain], skel: S.Skeleton):
    """Groups of chains that make one sheet: ``[(kind, columns, links)]``.  A chain without a neighbour is left
    out."""
    world = skel.world_transforms()
    cols = _columns(chains, skel, world)
    out = []
    for kind in PROXY_KINDS:
        mine = [c for c in cols if c.chain.kind == kind]
        if len(mine) < 2:
            continue
        links = _links(mine)
        group = list(range(len(mine)))

        def root(i):
            while group[i] != i:
                i = group[i]
            return i

        for i, j in links:
            group[root(i)] = root(j)
        parts: Dict[int, List[int]] = {}
        for i in range(len(mine)):
            parts.setdefault(root(i), []).append(i)
        for members in parts.values():
            if len(members) < 2:
                continue
            new = {m: k for k, m in enumerate(members)}
            out.append((kind, [mine[m] for m in members], [(new[i], new[j]) for i, j in links if i in new]))
    return out


def _lerp(a, b):
    return tuple((x + y) * 0.5 for x, y in zip(a, b))


def _mix(a, b):
    out = {}
    for d in (a, b):
        for k, w in d.items():
            out[k] = out.get(k, 0.0) + 0.5 * w
    return sorted(out.items(), key=lambda t: -t[1])[:4]


def build(chains: Sequence[P.Chain], skel: S.Skeleton, stiffness=None,
          collide: bool = False, feel=None) -> List[Tuple[S.Mesh, List[str]]]:
    """``[(proxy mesh, names of the chains it replaces)]``.  ``skel``: the exported skeleton, holding the chains'
    bones under their names.  ``stiffness``: {kind: multiplier}; ``feel``: {kind: see ``core.physics.preset``}."""
    out = []
    for kind, cols, links in sheets(chains, skel):
        maps = cloth_maps(kind, (stiffness or {}).get(kind, 1.0), collide, (feel or {}).get(kind))
        mesh = S.Mesh("%s_proxy_%d" % (kind, len(out)))
        mesh.vertex_floats = {k: [] for k in FIXED}

        def vertex(pos, weights, row, rows, distance):
            mesh.positions.append(pos)
            tot = sum(w for _b, w in weights)
            mesh.weights.append([(b, w / tot) for b, w in weights])
            values = HELD if row == 0 else maps((row - 1) / float(max(rows - 2, 1)), distance)
            for k, lst in mesh.vertex_floats.items():
                lst.append(values[k])
            return len(mesh.positions) - 1

        def length(c, row):
            return sum(math.dist(c.pos[i], c.pos[i + 1]) for i in range(row))

        grid = []
        for c in cols:
            n = len(c.pos)
            grid.append([vertex(c.pos[r], list(c.weights(r).items()), r, n, length(c, r)) for r in range(n)])

        def face(ids):
            ids = [v for k, v in enumerate(ids) if v != ids[k - 1]]
            if len(ids) >= 3:
                mesh.faces.append(tuple(ids))

        for i, j in links:
            a, b = cols[i], cols[j]
            rows = max(len(a.pos), len(b.pos))
            ra = [min(r, len(a.pos) - 1) for r in range(rows)]
            rb = [min(r, len(b.pos) - 1) for r in range(rows)]
            mid = [vertex(_lerp(a.pos[ra[r]], b.pos[rb[r]]), _mix(a.weights(ra[r]), b.weights(rb[r])), r, rows,
                          (length(a, ra[r]) + length(b, rb[r])) * 0.5) for r in range(rows)]
            for r in range(rows - 1):
                face([grid[i][ra[r]], mid[r], mid[r + 1], grid[i][ra[r + 1]]])
                face([mid[r], grid[j][rb[r]], grid[j][rb[r + 1]], mid[r + 1]])
        finish(mesh)
        out.append((mesh, [c.chain.name for c in cols]))
    return out


def finish(mesh: S.Mesh) -> None:
    """Corner normals, UVs and the material ModelDoc expects of a proxy."""
    mesh.normals, mesh.uvs = [], []
    for f in mesh.faces:
        a, b, c = (mesh.positions[v] for v in f[:3])
        u, w = [y - x for x, y in zip(a, b)], [y - x for x, y in zip(a, c)]
        n = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
        ln = math.hypot(*n) or 1.0
        mesh.normals += [tuple(x / ln for x in n)] * len(f)
        mesh.uvs += [(0.0, 0.0)] * len(f)
    mesh.face_materials = [0] * len(mesh.faces)
    mesh.corner_colors, mesh.extra_uvs = [], {}


def free_body(mesh: S.Mesh, driven) -> None:
    """Keep the bones outside ``driven`` (indices) out of the solver's hands: simulated vertices lose their share
    of them (and stop being simulated when that is all they have), fixed vertices keep only them."""
    enable = mesh.vertex_floats["cloth_enable"]
    for i, vw in enumerate(mesh.weights):
        mine = [(b, w) for b, w in vw if b in driven and w > 0.0]
        body = [(b, w) for b, w in vw if b not in driven and w > 0.0]
        if enable[i] > 0.0 and not mine:
            for name, lst in mesh.vertex_floats.items():
                lst[i] = FIXED.get(name, 0.0)
        keep = mine if enable[i] > 0.0 else body or mine
        tot = sum(w for _b, w in keep)
        if tot > 0.0:
            mesh.weights[i] = [(b, w / tot) for b, w in keep]


def proxy_scene(mesh: S.Mesh, skel: S.Skeleton) -> S.Scene:
    return S.Scene(skeleton=skel, meshes=[mesh], materials=[S.Material(PROXY_MATERIAL, PROXY_MATERIAL)])
