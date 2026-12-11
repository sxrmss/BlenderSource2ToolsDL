"""Engine-neutral intermediate scene representation shared by every reader/writer.

CONVENTIONS (all format modules MUST follow them):
  * Space: Source engine space -- right-handed, Z-up, units = inches (1 Hammer unit).
    The Maya layer (maya_io) is the ONLY place that converts to/from Maya Y-up centimetres.
  * Quaternions are (x, y, z, w).
  * Bone transforms are LOCAL (parent-relative) bind-pose transforms.  A root bone has parent == -1.
  * Bones are ordered so that a parent always precedes its children.
  * Mesh data is "corner indexed" like DMX: ``faces`` holds polygons as tuples of *vertex* indices
    (into ``positions`` / ``weights``); per-corner attributes (normals, uvs) are flat lists aligned
    with the corners of ``faces`` in order (corner k of face f == running index).
  * UV v-coordinate follows the OpenGL / Maya convention (v=0 at the bottom of the image).
    Readers of formats that store DirectX-style v (top=0) must flip on read and writer must flip back.
  * Skin weights: per vertex list of (bone_index, weight) with weight > 0, sum ~= 1.
    ``bone_index`` indexes ``Scene.skeleton.bones``.
Pure python (3.7+ syntax, no numpy) so it runs in mayapy 2023-2027 and in plain CPython for tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]  # x, y, z, w

INCH_TO_CM = 2.54


# --------------------------------------------------------------------------- math helpers
def quat_mul(a: Quat, b: Quat) -> Quat:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_rotate(q: Quat, v: Vec3) -> Vec3:
    x, y, z, w = q
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def quat_conj(q: Quat) -> Quat:
    return (-q[0], -q[1], -q[2], q[3])


def quat_normalize(q: Quat) -> Quat:
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def euler_to_quat(pitch_y: float, yaw_z: float, roll_x: float) -> Quat:
    """Source QAngle (degrees: pitch about Y, yaw about Z, roll about X) -> quaternion."""
    sp, cp = math.sin(math.radians(pitch_y) / 2), math.cos(math.radians(pitch_y) / 2)
    sy, cy = math.sin(math.radians(yaw_z) / 2), math.cos(math.radians(yaw_z) / 2)
    sr, cr = math.sin(math.radians(roll_x) / 2), math.cos(math.radians(roll_x) / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def quat_to_euler(q: Quat) -> Tuple[float, float, float]:
    """Quaternion -> Source QAngle ``(pitch, yaw, roll)`` in degrees (inverse of :func:`euler_to_quat`)."""
    x, y, z, w = quat_normalize(q)
    m11 = 2.0 * (w * w + x * x) - 1.0
    m12 = 2.0 * (x * y + w * z)
    m13 = 2.0 * (x * z - w * y)
    m23 = 2.0 * (y * z + w * x)
    m33 = 2.0 * (w * w + z * z) - 1.0
    return (math.degrees(math.asin(max(-1.0, min(1.0, -m13)))), math.degrees(math.atan2(m12, m11)),
            math.degrees(math.atan2(m23, m33)))


# --------------------------------------------------------------------------- data classes
@dataclass
class Bone:
    name: str
    parent: int = -1
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Quat = (0.0, 0.0, 0.0, 1.0)


@dataclass
class Skeleton:
    bones: List[Bone] = field(default_factory=list)

    def index(self, name: str) -> int:
        """Case-insensitive lookup; returns -1 when missing."""
        low = name.lower()
        for i, b in enumerate(self.bones):
            if b.name.lower() == low:
                return i
        return -1

    def world_transforms(self) -> List[Tuple[Vec3, Quat]]:
        """World (model-space) (position, rotation) for every bone."""
        out: List[Tuple[Vec3, Quat]] = []
        for b in self.bones:
            if b.parent < 0:
                out.append((b.position, b.rotation))
            else:
                pp, pq = out[b.parent]
                rp = quat_rotate(pq, b.position)
                out.append(((pp[0] + rp[0], pp[1] + rp[1], pp[2] + rp[2]), quat_normalize(quat_mul(pq, b.rotation))))
        return out


@dataclass
class Material:
    name: str                      # short name used by faces (e.g. "necro_upper")
    path: str = ""                 # engine material path, e.g. "models/heroes_wip/necro/materials/necro_upper.vmat"
    textures: Dict[str, str] = field(default_factory=dict)  # role -> absolute image path ("color","normal","roughness","metalness","ao","emissive","mask")


@dataclass
class Mesh:
    name: str
    positions: List[Vec3] = field(default_factory=list)
    faces: List[Tuple[int, ...]] = field(default_factory=list)
    face_materials: List[int] = field(default_factory=list)       # index into Scene.materials, one per face
    normals: List[Vec3] = field(default_factory=list)              # per corner (may be empty)
    uvs: List[Vec2] = field(default_factory=list)                  # per corner, UV set 0 (may be empty)
    extra_uvs: Dict[str, List[Vec2]] = field(default_factory=dict)  # name -> per corner
    weights: List[List[Tuple[int, float]]] = field(default_factory=list)  # per vertex (empty => rigid/unskinned)
    parent_bone: int = -1          # for rigid meshes attached to a bone
    corner_colors: List[Tuple[float, float, float, float]] = field(default_factory=list)
    vertex_floats: Dict[str, List[float]] = field(default_factory=dict)   # painted maps (cloth_enable...), per vertex

    def corner_count(self) -> int:
        return sum(len(f) for f in self.faces)

    def validate(self) -> List[str]:
        errs = []
        nc = self.corner_count()
        if self.normals and len(self.normals) != nc:
            errs.append("%s: normals %d != corners %d" % (self.name, len(self.normals), nc))
        if self.uvs and len(self.uvs) != nc:
            errs.append("%s: uvs %d != corners %d" % (self.name, len(self.uvs), nc))
        if self.face_materials and len(self.face_materials) != len(self.faces):
            errs.append("%s: face_materials %d != faces %d" % (self.name, len(self.face_materials), len(self.faces)))
        if self.weights and len(self.weights) != len(self.positions):
            errs.append("%s: weights %d != verts %d" % (self.name, len(self.weights), len(self.positions)))
        nv = len(self.positions)
        for f in self.faces:
            for v in f:
                if v < 0 or v >= nv:
                    errs.append("%s: face index %d out of range" % (self.name, v))
                    return errs
        return errs


@dataclass
class AnimFrame:
    """Local transforms for animated bones at one frame: bone index -> (pos, rot)."""
    transforms: Dict[int, Tuple[Vec3, Quat]] = field(default_factory=dict)


@dataclass
class Animation:
    name: str
    fps: float = 30.0
    frames: List[AnimFrame] = field(default_factory=list)


@dataclass
class Attachment:
    name: str
    parent_bone: str
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Quat = (0.0, 0.0, 0.0, 1.0)


def transform_scene(scene: "Scene", rotate_z_deg: float = 0.0, scale: float = 1.0,
                    translate: Vec3 = (0.0, 0.0, 0.0)) -> "Scene":
    """Rigidly rotate (about +Z, through the origin), uniformly scale (about the origin) and translate a
    whole scene IN PLACE: meshes, normals, root bones and attachments.  Proportions never change, so
    this is the safe "align a custom model to a hero" operation (feet stay on z=0 when translate.z=0).
    """
    half = math.radians(rotate_z_deg) / 2.0
    q = (0.0, 0.0, math.sin(half), math.cos(half))
    tx, ty, tz = translate

    def xf(p):
        r = quat_rotate(q, p)
        return (r[0] * scale + tx, r[1] * scale + ty, r[2] * scale + tz)

    for b in scene.skeleton.bones:
        if b.parent < 0:
            b.position = xf(b.position)
            b.rotation = quat_normalize(quat_mul(q, b.rotation))
        else:
            b.position = (b.position[0] * scale, b.position[1] * scale, b.position[2] * scale)
    for m in scene.meshes:
        m.positions = [xf(p) for p in m.positions]
        m.normals = [quat_rotate(q, n) for n in m.normals]
    for a in scene.attachments:
        a.position = (a.position[0] * scale, a.position[1] * scale, a.position[2] * scale)
    return scene


@dataclass
class Scene:
    skeleton: Skeleton = field(default_factory=Skeleton)
    meshes: List[Mesh] = field(default_factory=list)
    materials: List[Material] = field(default_factory=list)
    animations: List[Animation] = field(default_factory=list)
    attachments: List[Attachment] = field(default_factory=list)
    source_path: str = ""

    def material_index(self, name: str, path: str = "") -> int:
        """Find-or-add a material by name."""
        for i, m in enumerate(self.materials):
            if m.name == name:
                return i
        self.materials.append(Material(name=name, path=path))
        return len(self.materials) - 1

    def validate(self) -> List[str]:
        errs = []
        for i, b in enumerate(self.skeleton.bones):
            if b.parent >= i:
                errs.append("bone %s parent index %d not before it" % (b.name, b.parent))
        nb = len(self.skeleton.bones)
        for m in self.meshes:
            errs += m.validate()
            for vw in m.weights:
                for bi, _w in vw:
                    if bi < 0 or bi >= nb:
                        errs.append("%s: weight bone index %d out of range" % (m.name, bi))
                        break
        return errs
