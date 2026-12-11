"""Guess a bone map {custom bone: hero bone} for rigs that don't use Source / ValveBiped names (pure python).

Works from the bone names (Blender ``arm.l`` / ``upper_arm.L``, Mixamo ``mixamorig:LeftUpLeg``, Unreal / 3ds Max
``upperarm_l`` / ``Bip01 L Thigh``, short ``armu.l`` / ``legd.r``, MikuMikuDance ``腕.L`` / ``左ひじ`` ...) plus the
shape of the skeleton:

* the pelvis is the joint where both legs start (whatever it is called);
* spine / chest / torso joints between the pelvis and the head are matched to the hero's spine joints by height;
* missing arm / leg links are filled in by walking up from the hand / foot (hand -> lower arm -> upper arm);
* left / right come from the name, else from the side of the body the joint is on.

Only bones the hero actually has are returned.  Unmapped custom bones keep working: their weights go to the
nearest mapped parent.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Optional

from . import scene as S

__all__ = ["clean_name", "guess_bone_map", "count_core", "best_map", "drop_idle_copies"]

_FBX = re.compile(r"FBXASC(\d{3})")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SEP = re.compile(r"[\s._\-:|]+")
_PREFIXES = ("mixamorig", "valvebiped", "bip01", "bip001", "biped", "def", "org", "mch", "jnt", "bn", "b", "j",
             "bone", "joint", "ctrl", "rig", "skel", "character", "armature")
_SIDE_TOKENS = {"l": "L", "left": "L", "lf": "L", "lft": "L", "r": "R", "right": "R", "rt": "R", "rgt": "R"}

# hero bones the scale / facing fit relies on
CORE = ("pelvis", "spine_0", "spine_1", "spine_2", "spine_3", "neck_0", "head", "clavicle_L", "clavicle_R",
        "arm_upper_L", "arm_upper_R", "arm_lower_L", "arm_lower_R", "hand_L", "hand_R", "leg_upper_L",
        "leg_upper_R", "leg_lower_L", "leg_lower_R", "ankle_L", "ankle_R")


# MikuMikuDance (PMX / PMD) bone names -> the English words the classifier knows.  Longest first, so 足首 (ankle)
# wins over 足 (leg) and 手首 (wrist) over 首 (neck).  Words that are not here (前髪, スカート ...) stay as they are.
_MMD = (("全ての親", "master"), ("センター", "center"), ("グルーブ", "groove"), ("下半身", "pelvis"),
        ("上半身", "spine"), ("手首", "hand"), ("足首", "foot"), ("つま先", "toe"), ("爪先", "toe"), ("親指", "thumb"),
        ("人指", "index"), ("人差指", "index"), ("中指", "middle"), ("薬指", "ring"), ("小指", "pinky"),
        ("ひじ", "forearm"), ("肘", "forearm"), ("ひざ", "calf"), ("膝", "calf"), ("両目", "botheyes"),
        ("ダミー", "dummy"), ("首", "neck"), ("頭", "head"), ("肩", "shoulder"), ("腕", "upperarm"), ("足", "thigh"),
        ("目", "eye"), ("捩", "twist"), ("先", "end"), ("左", "l"), ("右", "r"))
_MMD_RE = re.compile("|".join(re.escape(k) for k, _v in _MMD))
_MMD_WORD = dict(_MMD)
_CJK = re.compile("[぀-ヿ㐀-鿿]")


def translate_mmd(name: str) -> str:
    """MikuMikuDance bone names in English words (``左ひじ`` -> ``l forearm``, ``上半身2`` -> ``spine 2``); full-width
    letters / digits become ASCII.  Names without Japanese text are returned unchanged."""
    if not _CJK.search(name):
        return name
    name = mmd_deform_source(name)
    return _MMD_RE.sub(lambda m: " %s " % _MMD_WORD[m.group(0)], name)


def mmd_deform_source(name):
    """Canonical limb driven by an MMD semi-standard deform bone."""
    normalized = unicodedata.normalize("NFKC", name)
    m = re.fullmatch(r"(.*[左右])(足首|足|ひざ|膝)D", normalized, re.IGNORECASE)
    if m:
        return m[1] + m[2]
    return re.sub(r"([左右])足先EX$", r"\1つま先", normalized, flags=re.IGNORECASE)


def clean_name(name: str) -> str:
    """Readable bone name: FBX escapes decoded (``armuFBXASC046l`` -> ``armu.l``), namespace / path removed."""
    name = _FBX.sub(lambda m: chr(int(m.group(1))), name)
    return name.split("|")[-1]


def _tokens(name: str):
    """(side "L"/"R"/None, [lower-case tokens without side / prefixes])."""
    n = translate_mmd(clean_name(name))
    n = n.split(":")[-1] if ":" in n and not n.lower().startswith("mixamorig") else n.replace(":", " ")
    n = _CAMEL.sub(" ", n)
    toks = [t.lower() for t in _SEP.split(n) if t]
    side = None
    out = []
    for t in toks:
        if t in _SIDE_TOKENS and side is None:
            side = _SIDE_TOKENS[t]
            continue
        out.append(t)
    while len(out) > 1 and out[0] in _PREFIXES:
        out.pop(0)
    # glued suffix / prefix sides: "thighl", "lthigh" are too ambiguous; only trailing ".l"-style handled above
    return side, out


_HELPER_WORDS = {"weapon", "target", "ik", "fk", "ctrl", "control", "pole", "attach", "attachment", "prop", "aim",
                 "helper", "twist", "roll", "end", "nub", "tip", "null", "socket", "ikt", "pv", "offset", "dummy",
                 "shadow"}
_NUM = re.compile(r"^(.*?)(\d+)$")


def _split_num(tokens):
    """['spine', '01'] / ['spine01'] -> ('spine', 1); no number -> (joined, None)."""
    joined = "".join(tokens)
    m = _NUM.match(joined)
    if m and m.group(1):
        return m.group(1), int(m.group(2))
    return joined, None


_FINGERS = (("thumb", "thumb"), ("index", "index"), ("pointer", "index"), ("middle", "middle"), ("mid", "middle"),
            ("ring", "ring"), ("pinky", "pinky"), ("little", "pinky"), ("small", "pinky"))


def _classify(tokens) -> Optional[tuple]:
    """('part', segment) for a bone (side removed).  Parts: pelvis spine neck head jaw clavicle arm_upper
    arm_lower hand finger:<type> leg_upper leg_lower ankle ball ear tail eye."""
    words = " ".join(tokens)
    base, num = _split_num(tokens)
    for key, f in _FINGERS:
        if key in base and ("finger" in base or base.startswith(key) or "hand" in base):
            return ("finger:" + f, num)
    if base in ("pelvis", "hips", "hip", "root", "cog", "pelv"):
        return ("pelvis", None)
    if base in ("spine", "chest", "torso", "abdomen", "belly", "waist", "spineupper", "spinelower", "upperchest",
                "back", "stomach", "ribs", "ribcage"):
        return ("spine", num)
    if base in ("neck",):
        return ("neck", num)
    if base in ("head",):
        return ("head", None)
    if base in ("jaw", "chin", "mouth"):
        return ("jaw", None)
    if base in ("eye", "eyeball"):
        return ("eye", None)
    if base in ("ear",):
        return ("ear", num)
    if base in ("tail",):
        return ("tail", num)
    if base in ("clavicle", "collar", "collarbone", "shoulder", "clav", "scapula"):
        return ("clavicle", None)
    if base in ("upperarm", "uparm", "armupper", "armu", "arm", "humerus", "armup", "uarm", "bicep"):
        return ("arm_upper", None)
    if base in ("forearm", "lowerarm", "armlower", "arml", "armd", "elbow", "lowarm", "larm", "armlow",
                "armdown", "radius"):
        return ("arm_lower", None)
    if base in ("hand", "wrist", "palm"):
        return ("hand", None)
    if base in ("thigh", "upleg", "upperleg", "legupper", "legu", "uleg", "legup", "femur"):
        return ("leg_upper", None)
    if base in ("calf", "shin", "knee", "lowerleg", "leglower", "legd", "lowleg", "lleg", "leg", "legdown",
                "legl", "tibia"):
        return ("leg_lower", None)
    if base in ("foot", "ankle", "heel"):
        return ("ankle", None)
    if base in ("toe", "toes", "ball", "toebase", "footend", "toe0"):
        return ("ball", None)
    if "finger" in words:
        return ("finger:any", num)
    return None


def _height(world, i):
    return world[i][2]


def guess_bone_map(skel: S.Skeleton, hero_names: Iterable[str]) -> Dict[str, str]:
    """``{custom bone name: hero bone name}`` for a skeleton in Source space (Z up)."""
    hero = set(hero_names)
    hero_low = {h.lower(): h for h in hero}
    world = [w[0] for w in skel.world_transforms()]
    n = len(skel.bones)
    children = {i: [] for i in range(n)}
    for i, b in enumerate(skel.bones):
        if b.parent >= 0:
            children[b.parent].append(i)
    info = []
    bone_names = {b.name for b in skel.bones}
    for i, b in enumerate(skel.bones):
        side, toks = _tokens(b.name)
        cls = None
        canonical = mmd_deform_source(b.name)
        if canonical != b.name and canonical in bone_names:
            toks = []  # the motion bone places the fit joint; its deform copy shares its weights
        if _HELPER_WORDS.intersection(toks):    # IK targets, weapon / attachment helpers, twist, ends
            toks = []
        for k in range(len(toks)):              # unknown leading words (rig / character prefixes) are dropped
            cls = _classify(toks[k:])
            if cls:
                break
        info.append((side, cls))

    out: Dict[int, str] = {}
    used = set()

    def put(i, hero_name):
        h = hero_low.get(hero_name.lower())
        if h and h not in used and i not in out:
            out[i] = h
            used.add(h)
            return True
        return False

    def parent_part(i):
        p = skel.bones[i].parent
        return info[p][1][0] if p >= 0 and info[p][1] else None

    # --- limbs and singles by name (a bone that repeats its parent's part, e.g. hand2 under hand, is skipped)
    limb = {"clavicle": "clavicle_%s", "arm_upper": "arm_upper_%s", "arm_lower": "arm_lower_%s",
            "hand": "hand_%s", "leg_upper": "leg_upper_%s", "leg_lower": "leg_lower_%s", "ankle": "ankle_%s",
            "ball": "ball_%s"}
    for i, (side, cls) in enumerate(info):
        if not cls:
            continue
        part, num = cls
        if parent_part(i) == part and part not in ("spine", "neck", "tail", "ear") and not part.startswith("finger"):
            continue
        if part in limb:
            sd = side or _side_from_x(world, i)
            if sd:
                put(i, limb[part] % sd)
        elif part == "head":
            put(i, "head")
        elif part == "jaw":
            put(i, "jaw_0") or put(i, "jaw")
        elif part == "eye":
            sd = side or _side_from_x(world, i)
            if sd:
                put(i, "eye_%s" % sd)

    # --- pelvis: where both upper legs start (overrides names like "spine" / "hips")
    legs = [i for i, h in out.items() if h.startswith("leg_upper_")]
    pelvis = None
    if len(legs) == 2 and skel.bones[legs[0]].parent == skel.bones[legs[1]].parent >= 0:
        pelvis = skel.bones[legs[0]].parent
    if pelvis is None:
        cand = [i for i, (_s, c) in enumerate(info) if c and c[0] == "pelvis"]
        pelvis = cand[0] if cand else None
    if pelvis is not None:
        out.pop(pelvis, None)
        put(pelvis, "pelvis")

    # --- fill arm / leg links upwards from hand / foot
    for sd in ("L", "R"):
        for chain in (("hand", "arm_lower", "arm_upper", "clavicle"), ("ankle", "leg_lower", "leg_upper")):
            idx = {h: i for i, h in out.items()}
            start = idx.get(hero_low.get(("%s_%s" % (chain[0], sd)).lower(), ""))
            if start is None:
                continue
            cur = start
            for part in chain[1:]:
                p = skel.bones[cur].parent
                if p < 0 or p == pelvis:
                    break
                hn = hero_low.get(("%s_%s" % (part, sd)).lower())
                if hn is None:
                    break
                if p in out:
                    if out[p] != hn:
                        break           # parent already something else (e.g. the spine): chain ends here
                    cur = p
                    continue
                pc = info[p][1]
                if pc and pc[0] in ("spine", "neck", "head", "pelvis"):
                    break
                put(p, hn)
                cur = p

    # --- spine / neck: joints between pelvis and head, matched to the hero's spine by height
    idx = {h: i for i, h in out.items()}
    head = idx.get("head")
    if head is None:
        # Some humanoid rigs name the head "face" and parent eyes directly to it.
        candidates = [i for i in range(n) if _tokens(skel.bones[i].name)[1] == ["face"]
                      and any(info[c][1] and info[c][1][0] == "eye" for c in children[i])]
        if len(candidates) == 1 and put(candidates[0], "head"):
            head = candidates[0]
    if pelvis is not None and head is not None:
        path = []
        p = skel.bones[head].parent
        # up to the pelvis, or to the joint the pelvis also hangs from (MMD: upper and lower body are siblings)
        above = set()
        q = skel.bones[pelvis].parent
        while q >= 0:
            above.add(q)
            q = skel.bones[q].parent
        while p >= 0 and p != pelvis and p not in above:
            path.append(p)
            p = skel.bones[p].parent
        path.reverse()
        if (p == pelvis or p in above) and path:
            necks = [i for i in path if info[i][1] and info[i][1][0] == "neck"]
            if not necks and len(path) >= 2 and any(
                    out.get(c, "").startswith("clavicle_") for c in children[path[-2]]):
                necks = [path[-1]]
            spines = [i for i in path if i not in necks]
            hneck = sorted(h for h in hero if re.match(r"^neck_\d+$", h))
            for i, h in zip(necks, hneck):
                put(i, h)
            hspine = sorted(h for h in hero if re.match(r"^spine_\d+$", h))
            _match_by_height(spines, hspine, world, pelvis, head, put)

    # --- ears / tail chains: by order along the chain
    for part, fmt in (("ear", "ear_%d_%s"), ("tail", "tail_%d")):
        roots = [i for i, (s, c) in enumerate(info) if c and c[0] == part and parent_part(i) != part]
        for r in roots:
            sd = info[r][0] or _side_from_x(world, r)
            k, cur = 0, r
            while cur is not None:
                put(cur, fmt % ((k, sd) if "%s" in fmt else (k,)))
                nxt = [c for c in children[cur] if info[c][1] and info[c][1][0] == part]
                cur = nxt[0] if nxt else None
                k += 1

    # --- fingers: type + order along the chain
    for i, (side, cls) in enumerate(info):
        if not cls or not cls[0].startswith("finger:") or cls[0] == "finger:any":
            continue
        if parent_part(i) == cls[0]:
            continue
        sd = side or _side_from_x(world, i)
        f = cls[0].split(":")[1]
        k, cur = 0, i
        while cur is not None and k < 3:
            put(cur, "finger_%s_%d_%s" % (f, k, sd))
            nxt = [c for c in children[cur] if info[c][1] and info[c][1][0] == cls[0]]
            cur = nxt[0] if nxt else None
            k += 1

    _biped_fingers(skel, world, put)
    return {skel.bones[i].name: h for i, h in out.items()}


_BIPED_FINGER = re.compile(r"^bip\w*?[ _.-]+([lr])[ _.-]+finger(\d)(\d?)(?![\da-z])", re.I)


def _biped_fingers(skel, world, put):
    """3ds Max Biped fingers: ``Bip01 L Finger0`` (the thumb), ``Finger01``, ``Finger1`` (the index) ...  A hand
    with a single finger besides the thumb has all four in it: it follows the hero's middle one."""
    found = []
    for i, b in enumerate(skel.bones):
        m = _BIPED_FINGER.match(clean_name(b.name))
        if m and not re.search(r"(end|nub)", b.name, re.I):
            found.append((i, m.group(1).upper(), int(m.group(2)), int(m.group(3) or 0)))
    for side in "LR":
        mine = [f for f in found if f[1] == side]
        kinds = ["thumb", "index", "middle", "ring", "pinky"]
        if {f[2] for f in mine} == {0, 1}:
            kinds[1] = "middle"
        for i, _s, finger, joint in mine:
            if finger < len(kinds):
                put(i, "finger_%s_%d_%s" % (kinds[finger], joint, side))


def _side_from_x(world, i):
    """Side from position when the name has none: Source heroes face +X so their left is +Y."""
    y = world[i][1]
    return None if abs(y) < 1e-3 else ("L" if y > 0 else "R")


def _match_by_height(src, hero_spine, world, pelvis, head, put):
    """Assign source spine joints to hero spine joints by relative height between pelvis and head."""
    if not src or not hero_spine:
        return
    z0, z1 = _height(world, pelvis), _height(world, head)
    span = (z1 - z0) or 1.0
    ts = [(_height(world, i) - z0) / span for i in src]
    m = len(hero_spine)
    if len(src) >= m:                       # more source spine joints than hero ones: spread evenly
        for k, h in enumerate(hero_spine):
            put(src[round(k * (len(src) - 1) / max(m - 1, 1))], h)
        return
    # fewer: each source joint takes the hero spine slot nearest its relative height (hero spine spread 0..0.6)
    slots = [0.05 + 0.55 * k / max(m - 1, 1) for k in range(m)]
    taken = set()
    for i, t in sorted(zip(src, ts), key=lambda x: x[1]):
        best = min((k for k in range(m) if k not in taken), key=lambda k: abs(slots[k] - t), default=None)
        if best is not None:
            taken.add(best)
            put(i, hero_spine[best])


def count_core(bone_map: Dict[str, str]) -> int:
    """How many of the hero's core bones a map reaches (to pick the better of two maps)."""
    vals = set(bone_map.values())
    return sum(1 for c in CORE if c in vals)


def drop_idle_copies(scene: S.Scene) -> int:
    """Remove the copies of the skeleton no mesh follows (some exporters keep one per outfit) from ``scene``, so
    bones are looked up in the one that moves the model.  Returns the number of bones removed."""
    bones = scene.skeleton.bones
    n = len(bones)
    children: Dict[int, List[int]] = {i: [] for i in range(n)}
    for i, b in enumerate(bones):
        if b.parent >= 0:
            children[b.parent].append(i)
    weighted = [False] * n
    for m in scene.meshes:
        for vw in m.weights:
            for b, w in vw:
                if w > 0.0:
                    weighted[b] = True
        if m.parent_bone >= 0:
            weighted[m.parent_bone] = True
    for i in reversed(range(n)):                       # a bone counts when anything below it does
        if weighted[i] and bones[i].parent >= 0:
            weighted[bones[i].parent] = True

    def below(i):
        out = [i]
        for c in children[i]:
            out += below(c)
        return out

    def key(i):
        return re.sub(r"[._]\d+$", "", clean_name(bones[i].name).lower())

    roots = [i for i, b in enumerate(bones) if b.parent < 0]
    drop = set()
    for group in [roots] + list(children.values()):
        live = {key(i) for r in group if weighted[r] for i in below(r)}
        for r in group:
            copy = below(r)
            if not weighted[r] and len(copy) >= 10 and sum(key(i) in live for i in copy) >= 0.5 * len(copy):
                drop.update(copy)
    if not drop:
        return 0
    keep = [i for i in range(n) if i not in drop]
    index = {old: new for new, old in enumerate(keep)}
    index[-1] = -1
    for i in keep:
        bones[i].parent = index[bones[i].parent]
    scene.skeleton.bones[:] = [bones[i] for i in keep]
    for m in scene.meshes:
        m.weights = [[(index[b], w) for b, w in vw if b in index] for vw in m.weights]
        m.parent_bone = index[m.parent_bone]
    for a in getattr(scene, "animations", None) or []:
        for f in a.frames:
            f.transforms = {index[b]: t for b, t in f.transforms.items() if b in index}
    return len(drop)


def _has_bone(skel: S.Skeleton, name: str) -> bool:
    low = name.lower().replace(".", "_")
    return any(b.name.lower().replace(".", "_") == low for b in skel.bones)


def best_map(skel: S.Skeleton, hero_names: Iterable[str], preset: Optional[Dict[str, str]] = None):
    """The bone map to use for ``skel``: the preset (e.g. ValveBiped) when it fits the rig, otherwise the guessed
    map with whatever preset entries do match on top.  Returns ``(map, "preset" | "guessed")``."""
    hero = set(hero_names)
    hits = {k: v for k, v in (preset or {}).items() if v in hero and _has_bone(skel, k)}
    if count_core(hits) >= 10:
        return dict(preset), "preset"
    guess = guess_bone_map(skel, hero)
    if count_core(guess) <= count_core(hits):
        return dict(preset or {}), "preset"
    taken = set(hits.values())
    out = {k: v for k, v in guess.items() if v not in taken and k not in hits}
    out.update(hits)
    return out, "guessed"
