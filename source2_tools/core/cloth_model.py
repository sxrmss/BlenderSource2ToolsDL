"""The cloth CS2's resourcecompiler makes of ModelDoc ClothChain settings (pure python), for the physics preview.

    cloth = compile_cloth([chain, ...], params, defaults)
    chain: list of joints, parents first, each {"name", "parent" (None for the root), "pos", "rot", "params"}:
           "pos"/"rot" in model space (inches, xyzw), "params" as ``core.physics.joint_params`` writes them.
    defaults: per chain, the settings a joint doesn't name (``attrs_defaults``); None: the compiler's own.
    params: the ClothParams node.

Found by compiling test models.  Not covered: hinges, ropes, proxies.
"""
from __future__ import annotations

import math

ROPE_MASS = 8.0            # node mass = this * summed rest length of its rods
GRAVITY = 360.0
GOLD = 0.618               # of a joint's twist_relax: share of its parent edge; the rest goes to the child edges
BEND_ONLY_MAX = 16384.0
DEFAULTS = {"simulate": True, "allow_rotation": True, "stretch_spring": 1.0, "antishrink": 1.0, "bend_spring": 1.0,
            "torsion_spring": 0.0, "suspender": 0.0, "extra_iterations": 0, "goal_strength": 0.0, "goal_damping": 0.0,
            "gravity_z": 1.0, "mass": 1.0, "child_sibling_spring": 0.0, "motion_bias": 0.0, "twist_relax": 0.0, "extrude_sides": 0,
            "extrude_radius": 5.0, "extrude_twist": 0.0, "stray_radius": 0.0, "stray_radius_stretchiness": 0.0,
            "collision_radius": 0.0, "friction": 0.0, "lock_translation": False}


# --------------------------------------------------------------------------- small vector math
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def _len(a): return math.sqrt(_dot(a, a))
def _scale(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _clamp(v, lo=0.0, hi=1.0): return max(lo, min(hi, v))


def _rotate(q, v):
    t = _scale(_cross(q[:3], v), 2.0)
    return _add(_add(v, _scale(t, q[3])), _cross(q[:3], t))


def _conj(q): return (-q[0], -q[1], -q[2], q[3])


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def _basis_quat(x, y, z):
    """Rotation whose axes are the unit vectors x, y, z."""
    tr = x[0] + y[1] + z[2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = ((y[2] - z[1]) / s, (z[0] - x[2]) / s, (x[1] - y[0]) / s, s / 4)
    elif x[0] > y[1] and x[0] > z[2]:
        s = math.sqrt(1.0 + x[0] - y[1] - z[2]) * 2
        q = (s / 4, (y[0] + x[1]) / s, (z[0] + x[2]) / s, (y[2] - z[1]) / s)
    elif y[1] > z[2]:
        s = math.sqrt(1.0 + y[1] - x[0] - z[2]) * 2
        q = ((y[0] + x[1]) / s, s / 4, (z[1] + y[2]) / s, (z[0] - x[2]) / s)
    else:
        s = math.sqrt(1.0 + z[2] - x[0] - y[1]) * 2
        q = ((z[0] + x[2]) / s, (z[1] + y[2]) / s, s / 4, (x[1] - y[0]) / s)
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


# --------------------------------------------------------------------------- formulas
def goal_attraction(strength, damping, bias=0.0):
    """(flAnimationForceAttraction, flAnimationVertexAttraction)."""
    force = _clamp(strength + bias) ** 3
    f = _clamp(strength) ** 3
    damping = _clamp(damping)
    if f < 1e-4:
        return force, 0.0
    if f >= 1.0:
        return force, damping
    z = damping / math.sqrt(f * (1.0 - f))
    return force, 1.0 - (1.0 - f) * (math.sqrt(1.0 + z * z) - z) ** 2


def extrude_offsets(sides, radius, twist):
    """Bone-local offsets of a joint's side nodes: a ring in the bone's YZ plane."""
    out = []
    for k in range(sides):
        a = math.radians(twist) + 2.0 * math.pi * k / sides
        out.append((0.0, radius * math.cos(a), radius * math.sin(a)))
    return out


def node_base_rotation(base, pos):
    """Bone rotation from current node positions (``pos[i]``): what the solver does with a node base."""
    q = _qmul(_axes(*(pos[base[k]] for k in ("x0", "x1", "y0", "y1"))), base["adjust"])
    return q


def _axes(x0, x1, y0, y1):
    y = _sub(y1, y0)
    z = _cross(_sub(x1, x0), y)
    y, z = _scale(y, 1.0 / (_len(y) or 1.0)), _scale(z, 1.0 / (_len(z) or 1.0))
    return _basis_quat(_cross(y, z), y, z)


# --------------------------------------------------------------------------- compile
class _Joint(object):
    __slots__ = ("name", "parent", "kids", "p", "pos", "rot", "static", "bone", "ring", "nodes", "driven", "i")


def attrs_defaults(attrs):
    """Settings a joint of a ClothChain gets from the chain's own "attrs" table when it does not name them."""
    return {k: v["default"] for k, v in (attrs or {}).items() if k in DEFAULTS and v.get("default") not in (None, "")}


def compile_cloth(chains, params=None, defaults=None):
    """Returns ``{"nodes", "rods", "strays", "twists", "node_bases", "ctrl_offsets", "reverse_offsets"}``.

    nodes: [{"name", "pos", "rot", "static", "rotation_locked", "driven" (a bone placed by its side nodes),
    "inv_mass", "force", "vertex", "gravity", "collision_radius", "friction", "layers", "joint": (chain, joint)}] in the
    compiler's order.  All other lists refer to nodes by index.
    rods: (a, b, max_dist, min_dist, weight0, relax): an iteration moves ``a`` by weight0 and ``b`` by 1 - weight0 of the error.
    strays: (node, max_dist, relax).  twists: (orient, end, twist_relax, swing_relax).
    node_bases: {"node", "x0", "x1", "y0", "y1", "adjust"}; bone rotation = node_base_rotation(base, positions).
    ctrl_offsets: (bone, side node, bone-local offset).  reverse_offsets: (bone, node, bone-local offset of the node).
    """
    params = params or {}
    nodes, rods, strays, twists, bases, ctrl, reverse = [], [], [], [], [], [], []
    stiff_map = {}
    all_joints = []
    bias = params.get("goal_strength_bias", 0.0)

    def add_node(j, c, name, pos, gravity, driven=False):
        force, vertex = goal_attraction(j.p["goal_strength"], j.p["goal_damping"], bias)
        mask = sum(1 << b for b in range(4) if j.p.get("collision_layer_%d" % b, True))
        nodes.append({"name": name, "pos": tuple(pos), "rot": tuple(j.rot), "static": j.static,
                      "rotation_locked": j.static and not j.p["allow_rotation"], "driven": driven, "force": force,
                      "vertex": vertex, "gravity": gravity, "inv_mass": 0.0 if j.static else 1.0,
                      "collision_radius": max(0.0, j.p["collision_radius"]), "friction": _clamp(j.p["friction"]),
                      "layers": mask, "joint": (c, j.i)})
        return len(nodes) - 1

    def weights(a, b, wa=1.0, wb=1.0):
        wa, wb = (0.0 if nodes[a]["static"] else wa), (0.0 if nodes[b]["static"] else wb)
        return wa / (wa + wb) if wa + wb > 0 else 0.0

    def rod(a, b, relax, shrink, w0):
        if not (nodes[a]["static"] and nodes[b]["static"]):
            d = _len(_sub(nodes[a]["pos"], nodes[b]["pos"]))
            rods.append((a, b, d, d * shrink, w0, relax))

    for c, chain in enumerate(chains):
        joints, by_name = [], {}
        for i, src in enumerate(chain):
            j = _Joint()
            j.i, j.name, j.parent, j.kids = i, src["name"], by_name.get(src.get("parent")), []
            j.p = dict(DEFAULTS, **((defaults[c] if defaults else None) or {}))
            j.p.update(src.get("params") or {})
            j.pos, j.rot = src["pos"], src.get("rot", (0.0, 0.0, 0.0, 1.0))
            j.static = not j.p["simulate"]
            sides = int(j.p["extrude_sides"]) if j.p["extrude_radius"] > 0 else 0
            j.driven = sides > 1
            if not j.driven:
                j.bone = add_node(j, c, j.name, j.pos, GRAVITY * j.p["gravity_z"])
            j.ring = [add_node(j, c, "$cc%s_%d" % (j.name, k), _add(j.pos, _rotate(j.rot, off)), GRAVITY * j.p["gravity_z"])
                      for k, off in enumerate(extrude_offsets(sides, j.p["extrude_radius"], j.p["extrude_twist"]))]
            if j.driven:
                j.bone = add_node(j, c, j.name, j.pos, 0.0, not j.static)
            for n in j.ring:
                ctrl.append((j.bone, n, _rotate(_conj(j.rot), _sub(nodes[n]["pos"], j.pos))))
            j.nodes = j.ring if j.driven else [j.bone] + j.ring
            if j.parent is not None:
                j.parent.kids.append(j)
            by_name[j.name] = j
            joints.append(j)
            if j.p["stray_radius"] > 0 and not j.static:
                for n in j.ring + [j.bone]:
                    strays.append((n, j.p["stray_radius"], 1.0 - _clamp(j.p["stray_radius_stretchiness"])))
        all_joints.append(joints)

        # rods: a joint's settings shape its own ring and what ties it to the joints above
        for j in joints:
            up, a = [], j.parent
            while a is not None:
                up.append(a)
                a = a.parent
            shrink, stretch = j.p["antishrink"], _clamp(j.p["stretch_spring"])
            bias_j = j.p["motion_bias"]
            links = []                                   # (joint above, relax)
            if up:
                links.append((up[0], stretch))
            for level, key in ((1, "bend_spring"), (2, "torsion_spring")):
                if j.p[key] > 0 and len(up) > level:
                    links.append((up[level], _clamp(j.p[key])))
            first = 3 if j.p["torsion_spring"] > 0 else 2 if j.p["bend_spring"] > 0 else 1
            if j.p["suspender"] > 0 and len(up) >= first:
                links.append((up[-1], _clamp(j.p["suspender"])))
            for _ in range(1 + max(0, int(j.p["extra_iterations"]))):
                ring = list(zip(j.nodes, j.nodes[1:]))
                if len(j.nodes) > 2:
                    ring.append((j.nodes[-1], j.nodes[0]))
                for a, b in ring:
                    rod(a, b, stretch, shrink, weights(a, b))
                for other, relax in links:
                    wp = (1.0 - max(bias_j, 0.0)) / max(other.p["mass"], 1e-6)
                    wc = (1.0 + min(bias_j, 0.0)) / max(j.p["mass"], 1e-6)
                    for a in other.nodes:
                        for b in j.nodes:
                            rod(a, b, relax, shrink, weights(a, b, wp, wc))

            spring = _clamp(j.p["child_sibling_spring"])
            for x, kid in enumerate(j.kids):
                for other in j.kids[x + 1:] if spring > 0 else ():
                    for a in kid.nodes:
                        for b in other.nodes:
                            rod(a, b, spring, 1.0, weights(a, b))

        # twists: bare joints only, wherever one end of the link has twist_relax
        count, twisted = {}, set()
        for j in joints:
            p = j.parent
            if p is None or p.driven or j.driven or not (p.p["twist_relax"] > 0 or j.p["twist_relax"] > 0):
                continue
            twisted.update((p.i, j.i))
            if not nodes[p.bone]["rotation_locked"]:
                count[p.i] = count.get(p.i, 0) + 1
                t = 0.0 if p.static else (1.0 - GOLD) * p.p["twist_relax"]
                twists.append((p.bone, j.bone, t, 1.0 / count[p.i]))
            if not nodes[j.bone]["rotation_locked"]:
                count[j.i] = count.get(j.i, 0) + 1
                twists.append((j.bone, p.bone, GOLD * j.p["twist_relax"], 0.0 if j.kids else 1.0))

        # node bases: rotations of extruded joints.  The compiler pairs a joint with the NEXT JOINT OF THE LIST,
        # even where that is not its child.
        for i, j in enumerate(joints):
            last = i + 1 == len(joints)
            if len(joints) < 2 or (last and not j.ring):
                continue
            other = joints[i - 1] if last else joints[i + 1]
            lo, hi = (other, j) if last else (j, other)
            if not (j.ring or (other.driven and i not in twisted)):
                continue
            base = _node_base(nodes, lo.nodes, hi.nodes, j)
            if base is None:
                continue
            bases.append(base)
            if j.driven and not j.static:
                t = base["y1"] if not last else (other if len(joints) == 2 and len(other.ring) == 2 else j).ring[0]
                reverse.append((j.bone, t, _rotate(_conj(j.rot), _sub(nodes[t]["pos"], j.pos))))

    # masses
    total = [0.0] * len(nodes)
    for a, b, length, _mn, _w, _r in rods:
        total[a] += length
        total[b] += length
    for i, n in enumerate(nodes):
        if n["static"] or n["driven"] or total[i] <= 0:
            continue
        m = max(all_joints[n["joint"][0]][n["joint"][1]].p["mass"], 1e-6)
        n["inv_mass"] = 1.0 / m ** 2 if params.get("explicit_masses") else 1.0 / (ROPE_MASS * total[i] * m * m)

    # stiffness rods across every edge two side faces share (resourcecompiler's default is on)
    if params.get("add_stiffness_rods", True) or params.get("add_bend_only_rods"):
        for joints in all_joints:
            _stiffness_rods(joints, nodes, rods, params)

    return _sorted(nodes, rods, strays, twists, bases, ctrl, reverse)


def _node_base(nodes, lo, hi, j):
    """X = the longest pair of the two rings' nodes, Y = the pair spanning the largest area with it."""
    ids = list(lo) + list(hi)
    P = {i: nodes[i]["pos"] for i in ids}
    pairs = [(b, a) for x, a in enumerate(ids) for b in ids[x + 1:]]
    if len(pairs) < 3:
        return None
    x = max(pairs, key=lambda p: round(_len(_sub(P[p[0]], P[p[1]])), 4))
    vx = _sub(P[x[0]], P[x[1]])
    y = max(reversed(pairs), key=lambda p: round(_len(_cross(vx, _sub(P[p[0]], P[p[1]]))), 3))
    if _dot(_cross(vx, _sub(P[y[0]], P[y[1]])), _rotate(j.rot, (0.0, 0.0, 1.0))) < 0:
        y = (y[1], y[0])
    q = _axes(P[x[0]], P[x[1]], P[y[0]], P[y[1]])
    return {"node": j.bone, "x0": x[0], "x1": x[1], "y0": y[0], "y1": y[1], "adjust": _qmul(_conj(q), tuple(j.rot))}


def _stiffness_rods(joints, nodes, rods, params):
    faces = {}                                           # edge -> [(neighbour of a, neighbour of b)], one per face
    for j in joints:
        p = j.parent
        if p is None or len(j.ring) < 3 or len(p.ring) != len(j.ring):
            continue
        n = len(j.ring)
        for k in range(n):
            q = (p.ring[k], p.ring[(k + 1) % n], j.ring[(k + 1) % n], j.ring[k])
            for e in range(4):
                a, b, c, d = (q[(e + s) % 4] for s in range(4))
                faces.setdefault((a, b) if a < b else (b, a), []).append((d, c) if a < b else (c, d))
    angle = math.pi * _clamp(params.get("add_curvature", 0.0))
    found = {}
    for (e0, e1), sides in faces.items():
        if len(sides) < 2:
            continue
        axis = _sub(nodes[e1]["pos"], nodes[e0]["pos"])
        axis = _scale(axis, 1.0 / (_len(axis) or 1.0))
        for a, b in zip(sides[0], sides[1]):
            if a == b or (nodes[a]["static"] and nodes[b]["static"]):
                continue
            va, vb = _sub(nodes[a]["pos"], nodes[e0]["pos"]), _sub(nodes[b]["pos"], nodes[e0]["pos"])
            ta, tb = _dot(va, axis), _dot(vb, axis)
            ha, hb = _len(_sub(va, _scale(axis, ta))), _len(_sub(vb, _scale(axis, tb)))
            flat = math.sqrt((ta - tb) ** 2 + (ha + hb) ** 2)
            fold = math.sqrt(max(0.0, (ta - tb) ** 2 + ha * ha + hb * hb - 2 * ha * hb * math.cos(angle)))
            fold = min(fold, _len(_sub(nodes[a]["pos"], nodes[b]["pos"])))
            key = (min(a, b), max(a, b))
            mx, mn = found.get(key, (0.0, 1e9))
            found[key] = (max(mx, flat), min(mn, fold))
    for (a, b), (mx, mn) in found.items():
        ia, ib = nodes[a]["inv_mass"], nodes[b]["inv_mass"]
        rods.append((a, b, BEND_ONLY_MAX if params.get("add_bend_only_rods") else mx, mn, ia / (ia + ib), 1.0))


def _sorted(nodes, rods, strays, twists, bases, ctrl, reverse):
    """Compiler's node order: rotation-locked fixed nodes, fixed nodes, free ones by distance (in rods) from a fixed node,
    then the bones that only follow their side nodes."""
    near, rings = {}, {bone for bone, _side, _offset in ctrl if nodes[bone]["gravity"] == 0.0}
    for a, b, *_ in rods:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    level = {i: 0 for i, n in enumerate(nodes) if n["static"]}
    queue = list(level)
    for i in queue:
        for k in near.get(i, ()):
            if k not in level:
                level[k] = level[i] + 1
                queue.append(k)
    order = sorted(range(len(nodes)), key=lambda i: (
        (0 if nodes[i]["rotation_locked"] else 1 if nodes[i]["static"] else 3 if nodes[i]["driven"] else 2),
        level.get(i, len(nodes)), nodes[i]["static"] and i in rings, i))
    new = {o: k for k, o in enumerate(order)}
    rods = sorted(((new[a], new[b]) + tuple(r) for a, b, *r in rods), key=lambda r: r[:2])
    for b in bases:
        for k in ("node", "x0", "x1", "y0", "y1"):
            b[k] = new[b[k]]
    return {"nodes": [nodes[i] for i in order], "rods": rods,
            "strays": sorted((new[i],) + tuple(r) for i, *r in strays),
            "twists": [(new[a], new[b]) + tuple(r) for a, b, *r in twists], "node_bases": bases,
            "ctrl_offsets": [(new[a], new[b], o) for a, b, o in ctrl],
            "reverse_offsets": [(new[a], new[b], o) for a, b, o in reverse]}
