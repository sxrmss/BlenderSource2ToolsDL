"""Source (Z-up, inches, facing +X, left +Y) <-> Blender (Z-up, metres, facing -Y, left +X).  THE only place.

A rotation of -90 degrees about Z plus a uniform scale (determinant +1: no mirroring, no winding flip):
    blender = (src.y, -src.x, src.z) * 0.0254          src = (-bl.y, bl.x, bl.z) / 0.0254
Directions use the same rotation without the scale.  Quaternions follow the vector part:
    src (x, y, z, w) -> Blender Quaternion (w, y, -x, z).
Heroes land facing Blender's front view (-Y), about 2 m tall.
"""
from __future__ import annotations

from mathutils import Matrix, Quaternion, Vector

INCH = 0.0254
TO_INCH = 1.0 / INCH


def pos_to_bl(p):
    return (p[1] * INCH, -p[0] * INCH, p[2] * INCH)


def pos_to_source(p):
    return (-p[1] * TO_INCH, p[0] * TO_INCH, p[2] * TO_INCH)


def dir_to_bl(n):
    return (n[1], -n[0], n[2])


def dir_to_source(n):
    return (-n[1], n[0], n[2])


def quat_to_bl(q) -> Quaternion:
    return Quaternion((q[3], q[1], -q[0], q[2]))


def quat_to_source(q):
    return (-q.y, q.x, q.z, q.w)


def positions_to_bl(ps):
    s = INCH
    return [(p[1] * s, -p[0] * s, p[2] * s) for p in ps]


def positions_to_source(ps):
    s = TO_INCH
    return [(-p[1] * s, p[0] * s, p[2] * s) for p in ps]


def matrix_from_source(pos, quat) -> Matrix:
    """Source local (pos inches, quat xyzw) -> Blender 4x4 matrix (metres)."""
    m = quat_to_bl(quat).normalized().to_matrix().to_4x4()
    m.translation = Vector(pos_to_bl(pos))
    return m


def matrix_to_source(m: Matrix):
    """Blender 4x4 matrix -> (pos inches, quat xyzw) in Source space (scale discarded)."""
    t, q, _s = m.decompose()
    q.normalize()
    return pos_to_source(t), quat_to_source(q)


def no_scale(m: Matrix) -> Matrix:
    """Same rotation and translation, unit scale."""
    t, q, _s = m.decompose()
    out = q.to_matrix().to_4x4()
    out.translation = t
    return out
