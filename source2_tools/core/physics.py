"""Physics bones: the model's own hair / cloth / jiggle chains, carried into a hero swap (pure python).

A hero swap must keep every hero bone, but it may ADD bones as long as nothing animates them: Deadlock's cloth
solver moves them at runtime.  This module finds the bones of a custom rig that are worth keeping for that
(``detect_chains``), names them for Source (``ascii_name``) and works out the solver settings of every joint
(``joint_params``).

A chain is a small tree of joints.  Its root is pinned to the body (it only turns towards its first simulated
child, which is what makes its own part of the mesh swing); every other joint is a simulated particle.  Leaves get
an extra unweighted END joint, because a bone can only turn when it has a particle to aim at.

What stays rigid (weights fall back to the nearest hero bone, as for every other unmapped bone):

* hubs: a bone with three or more chain children (a skirt or coat parent) and everything above a rigid bone;
* structural bones, named parent / base / connect (MMD 親 / 元 / 接続);
* a lone bone sitting on its parent's joint (MMD "follow" bones such as 腕コート on the upper arm).

Positions are in whatever unit the skeleton uses; thresholds are relative to the skeleton's height and the solver
settings that are lengths (stray radius, collision radius) scale with ``unit`` (1.0 = Source inches).
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import scene as S

__all__ = ["KINDS", "KIND_LABELS", "SHEET_KINDS", "Joint", "Chain", "classify", "ascii_name", "detect_chains", "joint_params",
           "preset", "lengthen_tips", "FEELS", "jiggle_params", "PRESETS", "JIGGLE_KINDS", "WIDE_KINDS"]

KINDS = ("hair", "skirt", "coat", "sleeve", "ribbon", "tail", "accessory", "cloth", "breast")
KIND_LABELS = {"hair": "Hair", "skirt": "Skirt", "coat": "Coat / cape", "sleeve": "Hanging sleeve",
               "ribbon": "Ribbon / scarf", "tail": "Tail",
               "accessory": "Accessory", "cloth": "Cloth", "breast": "Jiggle (soft body)"}
JIGGLE_KINDS = ("breast",)            # single bones that wobble about their base instead of hanging
HUB = 3                               # this many chain children make a bone a rigid hub
FOLLOW_EPS = 0.03                     # of the skeleton height: a lone bone this close to its parent just follows it

# first match wins.  English words match whole tokens (or the start of one); Japanese matches anywhere.
_KEYWORDS: Sequence[Tuple[str, Tuple[str, ...], Tuple[str, ...]]] = (
    ("breast", ("breast", "boob", "bust", "oppai", "mune", "butt", "belly"), ("胸", "乳")),
    ("accessory", ("ornament", "earring", "pendant", "tassel", "charm", "necklace", "chain", "feather"),
     ("飾", "ピアス", "イヤリング", "ネックレス")),
    ("ribbon", ("ribbon", "bow", "scarf", "necktie", "tie", "muffler"),
     ("リボン", "スカーフ", "ネクタイ", "マフラー")),
    ("tail", ("tail",), ("尻尾", "しっぽ", "シッポ")),
    ("hair", ("hair", "bang", "bangs", "ahoge", "ponytail", "twintail", "braid", "pigtail", "fringe", "sideburn"),
     ("髪", "髮", "头发", "前发", "后发", "側髮", "ツインテ", "触覚", "アホ毛", "もみあげ", "ポニテ", "おさげ")),
    ("skirt", ("skirt", "dress", "hem", "frill"), ("スカート", "裾", "裙", "フリル", "ドレス")),
    ("sleeve", ("sleeve", "cuff"), ("袖",)),
    ("coat", ("coat", "cape", "cloak", "mantle", "jacket", "robe", "tailcoat"),
     ("コート", "マント", "ケープ", "羽織", "上着")),
    ("cloth", ("cloth", "strap", "belt", "flap", "veil", "hood", "string", "rope"), ("ベルト", "布", "紐", "ひも")),
)
_STRUCTURAL = (("root", "base", "parent", "connect", "connector", "attach", "socket"), ("親", "元", "接続"))
_HELPER = (("ik", "twist", "dummy", "shadow", "target", "pole", "ctrl", "control", "roll"), ("捩", "ダミー"))
_END = (("end", "tip", "nub"), ("先",))
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
_SPLIT = re.compile(r"[^A-Za-z]+")
_CJK = re.compile("[\\u3040-\\u30ff\\u3400-\\u9fff]")

# MikuMikuDance words in English, for the Source bone names (longest first)
_ROMAN = (("ツインテ", "twintail"), ("スカーフ", "scarf"), ("スカート", "skirt"), ("ジッパー", "zipper"),
          ("ネクタイ", "tie"), ("マフラー", "muffler"), ("フリル", "frill"), ("リボン", "ribbon"), ("ベルト", "belt"),
          ("コート", "coat"), ("マント", "cape"), ("ケープ", "cape"), ("アホ毛", "ahoge"), ("もみあげ", "sideburn"),
          ("ポニテ", "ponytail"), ("おさげ", "braid"), ("尻尾", "tail"), ("しっぽ", "tail"), ("手首", "wrist"),
          ("足首", "ankle"), ("触覚", "antenna"), ("帽子", "hat"), ("飾り", "ornament"), ("飾", "ornament"),
          ("接続", "connect"), ("ひじ", "elbow"), ("ひざ", "knee"), ("前", "front"), ("後", "back"), ("横", "side"),
          ("髪", "hair"), ("毛", "hair"), ("裾", "hem"), ("袖", "sleeve"), ("胸", "breast"), ("乳", "breast"),
          ("尻", "butt"), ("上", "upper"), ("下", "lower"), ("親", "parent"), ("元", "base"), ("先", "end"),
          ("錘", "weight"), ("腕", "arm"), ("手", "hand"), ("足", "leg"), ("頭", "head"), ("首", "neck"),
          ("肩", "shoulder"), ("羽", "feather"), ("布", "cloth"), ("紐", "string"), ("左", "L"), ("右", "R"))
_ROMAN_RE = re.compile("|".join(re.escape(k) for k, _v in _ROMAN))
_ROMAN_WORD = dict(_ROMAN)


class Joint(object):
    """One joint of a chain.  ``source``: bone name in the custom rig ("" for a made-up end joint);
    ``parent``: index into the chain's joints (-1 = the chain root)."""

    __slots__ = ("source", "name", "parent", "simulate", "end", "pos", "weighted")

    def __init__(self, source, parent, simulate, pos, end=False, weighted=True, name=""):
        self.source = source
        self.name = name
        self.parent = parent
        self.simulate = simulate
        self.end = end
        self.pos = tuple(pos)
        self.weighted = weighted

    def __repr__(self):
        return "Joint(%r, parent=%d, sim=%s%s)" % (self.name or self.source, self.parent, self.simulate,
                                                   ", end" if self.end else "")


class Chain(object):
    """``anchor``: the bone of the custom rig the chain hangs from (its parent)."""

    __slots__ = ("name", "kind", "anchor", "joints")

    def __init__(self, name, kind, anchor, joints):
        self.name = name
        self.kind = kind
        self.anchor = anchor
        self.joints = joints

    def __repr__(self):
        return "Chain(%r, %s, %d joints on %r)" % (self.name, self.kind, len(self.joints), self.anchor)


# --------------------------------------------------------------------------- names
def _words(name: str) -> List[str]:
    return [w.lower() for w in _SPLIT.split(_CAMEL.sub(" ", name)) if w]


def _has(name: str, table) -> bool:
    english, japanese = table
    if any(j in name for j in japanese):
        return True
    words = _words(name)
    return any(w == e or (len(e) >= 4 and w.startswith(e)) for w in words for e in english)


def classify(name: str) -> Optional[str]:
    """The physics kind a bone name suggests (``"hair"``, ``"skirt"`` ...) or None."""
    if _has(name, _HELPER):
        return None
    for kind, english, japanese in _KEYWORDS:
        if _has(name, (english, japanese)):
            return kind
    return None


def is_structural(name: str) -> bool:
    return _has(name, _STRUCTURAL)


def is_end(name: str) -> bool:
    return _has(name, _END)


def ascii_name(name: str, used: Optional[Set[str]] = None, fallback: str = "bone") -> str:
    """A Source-safe bone name (ASCII letters, digits, ``_``): MMD words in English, ``.L`` -> ``_L``.  Unique
    against ``used`` (compared lower-case; the result is added to it)."""
    n = unicodedata.normalize("NFKC", name or "")
    if _CJK.search(n):
        n = _ROMAN_RE.sub(lambda m: "_%s_" % _ROMAN_WORD[m.group(0)], n)
    n = re.sub(r"[^A-Za-z0-9]+", "_", n.encode("ascii", "ignore").decode("ascii")).strip("_")
    n = re.sub(r"_(l|r)$", lambda m: "_" + m.group(1).upper(), n)
    if not n or not re.search(r"[A-Za-z]", n):
        n = "%s_%s" % (fallback, n) if n else fallback
    if n[0].isdigit():
        n = "%s_%s" % (fallback, n)
    if used is not None:
        base, k = n, 1
        while n.lower() in used:
            k += 1
            m = re.match(r"^(.*)_([LR])$", base)
            n = "%s_%d_%s" % (m.group(1), k, m.group(2)) if m else "%s_%d" % (base, k)
        used.add(n.lower())
    return n


# --------------------------------------------------------------------------- detection
def _dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def detect_chains(skel: S.Skeleton, mapped: Iterable[str], weights: Optional[Dict[str, float]] = None,
                  kinds: Optional[Iterable[str]] = None, min_weight: float = 1e-4, mesh_kinds=None):
    """Chains of ``skel`` (the custom rig, any units) worth simulating.

    ``mapped``: names of the bones that already map to a hero bone (never part of a chain).
    ``weights``: {bone name: summed skin weight}; bones that neither carry weights nor lead to one are dropped
    (None = every bone counts).  ``kinds``: limit to these kinds.

    Returns ``(chains, rigid)``; ``rigid`` lists the names of bones that looked like physics bones but stay rigid.
    """
    names = [b.name for b in skel.bones]
    n = len(names)
    mapped = set(mapped)
    allowed = set(kinds) if kinds is not None else set(KINDS)
    world = [w[0] for w in skel.world_transforms()]
    zs = [p[2] for p in world] or [0.0]
    height = (max(zs) - min(zs)) or 1.0
    children: Dict[int, List[int]] = {i: [] for i in range(n)}
    for i, b in enumerate(skel.bones):
        if b.parent >= 0:
            children[b.parent].append(i)

    own = [True if weights is None else weights.get(nm, 0.0) > min_weight for nm in names]
    carrier = list(own)
    body_branch = [nm in mapped for nm in names]
    for i in reversed(range(n)):
        p = skel.bones[i].parent
        if carrier[i] and p >= 0:
            carrier[p] = True
        if body_branch[i] and p >= 0:
            body_branch[p] = True

    # Some rigs number garment joints without giving them a descriptive name. Require
    # a weighted garment mesh and consecutive links of one numbered family. This
    # excludes isolated corrective bones and branches that drive mapped anatomy.
    family = [re.sub(r"\d+", "#", nm) if any(c.isdigit() for c in nm) else None for nm in names]
    inferred = dict(mesh_kinds or {})
    for i in reversed(range(n)):
        if body_branch[i] or not family[i] or names[i] in inferred or _has(names[i], _HELPER):
            continue
        child_kinds = {inferred[names[c]] for c in children[i]
                       if family[c] == family[i] and names[c] in inferred}
        if len(child_kinds) == 1:
            inferred[names[i]] = child_kinds.pop()

    kind: List[Optional[str]] = [None] * n
    for i in range(n):                                   # parents first
        if names[i] in mapped or _has(names[i], _HELPER):
            continue
        k = classify(names[i])
        p = skel.bones[i].parent
        if k is None and inferred and not body_branch[i] and family[i]:
            neighbors = children[i] + ([p] if p >= 0 else [])
            if any(family[c] == family[i] for c in neighbors):
                k = inferred.get(names[i])
        if k is None and p >= 0 and not is_structural(names[p]):
            k = kind[p]                                  # oddly named links inside a chain
        kind[i] = k if k in allowed else None

    sim = [bool(kind[i]) and carrier[i] and not is_structural(names[i]) for i in range(n)]
    rigid: List[str] = [names[i] for i in range(n) if kind[i] and carrier[i] and is_structural(names[i])]

    def sim_children(i):
        return [c for c in children[i] if sim[c]]

    # hubs, and anything a rigid chain bone hangs from, stay rigid (children are visited first)
    for i in reversed(range(n)):
        if not sim[i]:
            continue
        kids = [c for c in children[i] if kind[c] and carrier[c]]
        # A weighted strand can carry several smaller locks along its length.
        # A continuing numbered strand distinguishes that joint from a fan root.
        strand = (own[i] and kind[i] == "hair" and family[i] and
                  any(own[c] and family[c] == family[i] for c in kids))
        if not strand and (any(not sim[c] for c in kids) or len(kids) >= HUB):
            sim[i] = False
            rigid.append(names[i])

    chains: List[Chain] = []
    for r in range(n):
        if not sim[r]:
            continue
        p = skel.bones[r].parent
        if p >= 0 and sim[p]:
            continue
        joints: List[Joint] = []

        def add(i, parent):
            idx = len(joints)
            joints.append(Joint(names[i], parent, parent >= 0, world[i], weighted=own[i]))
            kids = sim_children(i)
            for c in kids:
                add(c, idx)
            if not kids:
                joints.append(Joint("", idx, True, _end_point(i, parent), end=True, weighted=False))

        def _end_point(i, parent):
            cands = [c for c in children[i] if not own[c] and _dist(world[c], world[i]) > 1e-4 * height]
            if cands:
                best = max(cands, key=lambda c: (is_end(names[c]), _dist(world[c], world[i])))
                return world[best]
            if parent >= 0:
                a, b = joints[parent].pos, world[i]
                d = [y - x for x, y in zip(a, b)]
            else:
                d = [0.0, 0.0, -0.04 * height]
            ln = (sum(c * c for c in d) ** 0.5) or 1.0
            step = max(min(ln, 0.08 * height), 0.02 * height)
            return tuple(w + c / ln * step for w, c in zip(world[i], d))

        add(r, -1)
        real = [j for j in joints if not j.end]
        if len(real) == 1 and p >= 0 and _dist(world[r], world[p]) < FOLLOW_EPS * height:
            rigid.append(names[r])
            continue
        if not any(j.weighted for j in joints):
            continue
        # the chain is what most of its bones say it is (a coat bone carrying a sleeve is a sleeve)
        votes: Dict[str, int] = {}
        for j in real:
            k = classify(j.source)
            if k in allowed:
                votes[k] = votes.get(k, 0) + 1
        best = kind[r]
        for k in (classify(j.source) for j in reversed(real)):
            if k in votes and votes[k] >= votes.get(best, 0) and votes[k] * 2 >= len(real):
                best = k
                break
        chains.append(Chain(names[r], best, names[p] if p >= 0 else "", joints))
    return chains, sorted(set(rigid))


def lengthen_tips(chains: Iterable[Chain], middles: Dict[str, Sequence[float]], height: float) -> List[str]:
    """Move the end joints that sit too close to their bone: on a short lever the smallest push swings it wildly.

    ``middles``: {bone: middle of the mesh it carries}.  A strand's end goes to the far end of what the bone carries,
    a jiggle's into the middle of it.  Returns the names of the bones whose end moved."""
    out = []
    for ch in chains:
        for e in ch.joints:
            if not e.end or e.parent < 0:
                continue
            bone = ch.joints[e.parent]
            mid, length = middles.get(bone.source), _dist(e.pos, bone.pos)
            if ch.kind in JIGGLE_KINDS:
                if mid is not None and _dist(mid, bone.pos) > 1.5 * length:
                    e.pos = tuple(mid)
                    out.append(bone.source)
                continue
            d = [a - b for a, b in zip(e.pos, bone.pos)]
            n = length or 1.0
            want = 0.02 * height
            if mid is not None:
                want = max(want, min(2.0 * sum((a - b) * c / n for a, b, c in zip(mid, bone.pos, d)), 0.15 * height))
            if length > 1e-6 and want > 1.25 * length:
                e.pos = tuple(b + c / n * want for b, c in zip(bone.pos, d))
                out.append(bone.source)
    return out


# --------------------------------------------------------------------------- solver settings
# goal / goal_tip: pull towards the animated pose at the first simulated joint and at the tip (0 free, 1 rigid)
# stray: how far a joint may drift, as a fraction of its distance from the chain root
# radius: collision sphere in inches; 0 disables collision (the hero's capsules fit the hero, not the model)
HAIR_SWING_RADIANS = 0.3
# The end of a unit link moves by this chord when the preview swings through its limit.
_HAIR_TRAVEL = 2.0 * math.sin(HAIR_SWING_RADIANS / 2.0)
PRESETS: Dict[str, Dict[str, float]] = {
    "hair":      {"goal": 0.65, "goal_tip": 0.08, "damping": 0.02, "gravity": 0.65, "stray": _HAIR_TRAVEL, "friction": 0.05,
                  "radius": 0.0, "bend": 0.15},
    "skirt":     {"goal": 0.35, "goal_tip": 0.22, "damping": 0.10, "gravity": 1.0, "stray": 0.40, "friction": 0.2,
                  "radius": 0.0, "bend": 0.0},
    "coat":      {"goal": 0.32, "goal_tip": 0.20, "damping": 0.12, "gravity": 1.0, "stray": 0.30, "friction": 0.2,
                  "radius": 0.0, "bend": 0.0},
    "sleeve":    {"goal": 0.16, "goal_tip": 0.10, "damping": 0.10, "gravity": 1.0, "stray": 0.60, "friction": 0.2,
                  "radius": 0.0, "bend": 0.0},
    "ribbon":    {"goal": 0.35, "goal_tip": 0.20, "damping": 0.04, "gravity": 0.8, "stray": 0.60, "friction": 0.2,
                  "radius": 0.0, "bend": 0.0},
    "tail":      {"goal": 0.30, "goal_tip": 0.15, "damping": 0.05, "gravity": 0.6, "stray": 0.60, "friction": 0.2,
                  "radius": 0.0, "bend": 0.0},
    "accessory": {"goal": 0.30, "goal_tip": 0.20, "damping": 0.02, "gravity": 1.0, "stray": 0.70, "friction": 0.1,
                  "radius": 0.0, "bend": 0.0},
    "cloth":     {"goal": 0.30, "goal_tip": 0.15, "damping": 0.05, "gravity": 1.0, "stray": 0.50, "friction": 0.2,
                  "radius": 0.0, "bend": 0.0},
    "breast":    {"goal": 0.70, "goal_tip": 0.70, "damping": 0.10, "gravity": 0.3, "stray": 0.30, "friction": 0.0,
                  "radius": 0.0, "bend": 0.0},
}


def _depths(joints):
    """(depth of every joint, distance along the chain from the root)."""
    depth, dist = [], []
    for j in joints:
        if j.parent < 0:
            depth.append(0)
            dist.append(0.0)
        else:
            depth.append(depth[j.parent] + 1)
            dist.append(dist[j.parent] + _dist(j.pos, joints[j.parent].pos))
    return depth, dist


HIT_RADIUS = 0.4                                  # of a joint that collides with the body
COLLIDE_RADIUS = {"skirt": 1.0, "coat": 0.8}      # joint radius (inches) of the kinds that collide with the legs
SHEET_KINDS = ("skirt", "coat", "sleeve", "cloth")  # surfaces: their weights should blend between chains
WIDE_KINDS = ("tail", "ribbon", "accessory")        # strands given a width, which keeps them from twisting
WIDE_SIDES = 4
WIDE_RADIUS = (0.35, 0.5, 3.0)                      # of the mean link length; limits in inches


FEELS = ("softness", "bounce", "swing")              # 1 = as the preset has it


def preset(kind: str, collide: bool = False, feel: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Solver settings of a chain kind (a copy).  ``feel``: {one of ``FEELS``: multiplier}."""
    pr = dict(PRESETS.get(kind, PRESETS["cloth"]))
    soft, bounce, swing = (max(0.1, float((feel or {}).get(f, 1.0))) for f in FEELS)
    # the solver's pull is the goal cubed: this slows the spring down by ``soft``
    pr["goal"], pr["goal_tip"] = (min(1.0, pr[g] * soft ** (-2.0 / 3.0)) for g in ("goal", "goal_tip"))
    pr["damping"] = min(1.0, pr["damping"] / bounce)
    pr["stray"] *= swing
    if collide and kind in COLLIDE_RADIUS:
        pr["radius"] = COLLIDE_RADIUS[kind]
        if kind == "skirt":
            # The leg capsules supply displacement during a stride. Limit free swing at rest.
            pr["stray"] *= 0.72
            pr["damping"] = 0.18
    return pr


def joint_params(chain: Chain, unit: float = 1.0, stiffness: float = 1.0, collide: bool = False,
                 wide: bool = False, feel: Optional[Dict[str, float]] = None, hits: Optional[Dict[str, Sequence[bool]]] = None,
                 wind: bool = False) -> List[dict]:
    """ModelDoc ``ClothChain`` joint settings for every joint of ``chain`` (joint positions in Source inches times
    ``unit``).  ``stiffness`` scales the pull towards the animated pose (>1 = stiffer).  ``collide``: skirts and
    coats collide with the cloth capsules (only sensible when the capsules fit the model).  ``wide``: give tails,
    ribbons and accessories a width.  ``feel``: see ``preset``.  ``hits``: {joint: which of the four collision
    layers it collides with}, for cloth that collides with the body.  ``wind``: give it a width, which the wind needs
    to push on."""
    pr = preset(chain.kind, collide, feel)
    depth, dist = _depths(chain.joints)
    wide = (wide and chain.kind in WIDE_KINDS) or (wind and chain.kind not in JIGGLE_KINDS)
    links = [_dist(j.pos, chain.joints[j.parent].pos) / unit for j in chain.joints if j.parent >= 0]
    frac, low, high = WIDE_RADIUS
    width = max(low, min(high, frac * sum(links) / max(len(links), 1)))
    deepest = max(depth) or 1
    out = []
    for k, j in enumerate(chain.joints):
        t = (depth[k] - 1) / float(max(deepest - 1, 1)) if depth[k] > 0 else 0.0
        goal = max(0.0, min(1.0, (pr["goal"] + (pr["goal_tip"] - pr["goal"]) * t) * stiffness))
        d = {"joint_name": j.name or j.source}
        if j.parent >= 0:
            pj = chain.joints[j.parent]
            d["joint_parent"] = pj.name or pj.source
        d["simulate"] = bool(j.simulate)
        if not j.simulate:
            # Pin the position, but let the weighted root aim at its simulated child.
            d["allow_rotation"] = True
        d.update({
            "goal_strength": round(goal, 4), "goal_damping": pr["damping"], "gravity_z": pr["gravity"],
            "twist_relax": (0.18 if chain.kind == "hair" else 1.0) if j.simulate and not wide else 0.0,
            "world_collision": False, "world_friction": 0.0,
            "ground_friction": 0.0, "collision_radius": round(pr["radius"], 4) if j.simulate else 0.0,
            "stray_radius": round(max(dist[k] / unit * pr["stray"], 0.25), 4) if j.simulate else 0.0,
            "stray_radius_stretchiness": 0.0, "friction": pr["friction"] if j.simulate else 0.0,
            "bend_spring": pr["bend"], "torsion_spring": 0.0, "extra_iterations": 0, "suspender": 0.0,
        })
        # named even when off: left out, it takes the hero chains' default, a 15 inch wide ribbon
        d["extrude_sides"] = 0
        if wide:
            d.update({"extrude_sides": WIDE_SIDES, "extrude_radius": round(width, 4), "extrude_twist": 90.0})
        mine = (hits or {}).get(d["joint_name"])
        if mine is not None:
            for layer in range(4):
                d["collision_layer_%d" % layer] = bool(mine[layer])
            if any(mine) and j.simulate:
                d["collision_radius"] = round(max(pr["radius"], HIT_RADIUS), 4)
        elif not pr["radius"]:
            # a zero-radius joint still collides as a point unless it leaves every layer
            for layer in range(4):
                d["collision_layer_%d" % layer] = False
        out.append(d)
    return out


def jiggle_params(length: float, stiffness: float = 1.0) -> dict:
    """ModelDoc ``JiggleBone`` settings for a soft, short wobble (``length`` in Source inches)."""
    return {
        "jiggle_type": 1, "has_yaw_constraint": True, "has_pitch_constraint": True, "has_angle_constraint": True,
        "has_base_spring": False, "allow_flex_length": False, "invert_axes": False, "has_collision": False,
        "length": round(max(length, 0.5), 4), "tip_mass": 0.0, "angle_limit": 25.0,
        "min_yaw": -20.0, "max_yaw": 20.0, "yaw_friction": 0.0, "yaw_bounce": 0.0,
        "min_pitch": -20.0, "max_pitch": 20.0, "pitch_friction": 0.0, "pitch_bounce": 0.0,
        "base_mass": 0.0, "base_stiffness": 100.0, "base_damping": 0.0,
        "base_left_min": -1.0, "base_left_max": 1.0, "base_left_friction": 0.0,
        "base_up_min": -1.0, "base_up_max": 1.0, "base_up_friction": 0.0,
        "base_forward_min": -1.0, "base_forward_max": 1.0, "base_forward_friction": 0.0,
        "yaw_stiffness": round(140.0 * stiffness, 3), "yaw_damping": 6.0,
        "pitch_stiffness": round(140.0 * stiffness, 3), "pitch_damping": 6.0,
        "along_stiffness": 100.0, "along_damping": 0.0,
    }
