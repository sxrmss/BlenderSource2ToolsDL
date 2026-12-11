"""Look inside a compiled model (through Source2Viewer) for mistakes the compiler doesn't report."""
from __future__ import annotations

import os
import re
from typing import Iterable, List, Optional, Set

from . import paths
from ._run import run_tool

__all__ = ["cloth_driven_bones", "parse_cloth_driven", "stolen_bones", "frozen_bones"]


def parse_cloth_driven(text: str) -> Set[str]:
    """Bones the cloth solver moves, from the text of a model's PHYS block.  The solver lists its nodes fully fixed
    ones first; the fixed ones after them still get their rotation written back (vphysics2 0x27BA30).  The names
    starting with ``$`` are its own points, not bones."""
    names = re.search(r"m_CtrlName\s*=\s*\[(.*?)\]", text, re.S)
    fixed = (re.search(r"m_nRotLockStaticNodes\s*=\s*(\d+)", text)
             or re.search(r"m_nStaticNodes\s*=\s*(\d+)", text))
    if names is None or fixed is None:
        return set()
    nodes = re.findall(r'"([^"]*)"', names.group(1))
    return {n for n in nodes[int(fixed.group(1)):] if not n.startswith("$")}


def cloth_driven_bones(vmdl_c: str, s2v: Optional[str] = None) -> Optional[Set[str]]:
    """Bones the cloth solver moves in a compiled model; None when Source2Viewer is missing."""
    exe = s2v or paths.find_source2viewer()
    if not exe or not os.path.isfile(exe):
        return None
    _rc, text = run_tool([exe, "-i", vmdl_c, "-b", "PHYS"], timeout=120, check=False)
    return parse_cloth_driven(text)


def stolen_bones(driven: Iterable[str], allowed: Iterable[str]) -> List[str]:
    """The bones the cloth moves without being meant to.  With one of the body's among them, the model
    stays in its bind pose in game (see ``frozen_bones``)."""
    ok = {a.lower() for a in allowed}
    return sorted(d for d in driven if d.lower() not in ok)


def frozen_bones(driven: Iterable[str], skeleton, constrained: Iterable[str]) -> List[str]:
    """The ``constrained`` bones below one the cloth moves.  After the cloth the game rebuilds the bones under it
    from their parent and the animation, which undoes their constraints."""
    moved = {d.lower() for d in driven}
    bones = skeleton.bones
    below = [False] * len(bones)
    for i, b in enumerate(bones):
        below[i] = b.parent >= 0 and (below[b.parent] or bones[b.parent].name.lower() in moved)
    want = {c.lower() for c in constrained}
    return sorted(b.name for i, b in enumerate(bones) if below[i] and b.name.lower() in want)
