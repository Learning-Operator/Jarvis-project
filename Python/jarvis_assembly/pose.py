"""Rigid 3D poses: a position in millimetres plus a rotation as a unit quaternion.

Standard library only, so the assembly graph works without numpy. Conventions:
  * right-handed, z is up, units are millimetres;
  * a quaternion is (w, x, y, z);
  * ``Pose(p, q)`` maps a point from the child frame to the parent frame: parent = q * child + p.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

Vec = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]

IDENTITY_Q: Quat = (1.0, 0.0, 0.0, 0.0)
EPS = 1e-9


# ------------------------------------------------------------------ vectors

def v_add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec, s: float) -> Vec:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def v_norm(a: Vec) -> float:
    return math.sqrt(v_dot(a, a))


def v_unit(a: Vec) -> Vec:
    n = v_norm(a)
    if n < EPS:
        raise ValueError("cannot normalise a zero-length vector")
    return v_scale(a, 1.0 / n)


def vec(values: Iterable[float], what: str = "vector") -> Vec:
    out = tuple(float(v) for v in values)
    if len(out) != 3 or not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what}: expected three finite numbers")
    return out  # type: ignore[return-value]


# -------------------------------------------------------------- quaternions

def q_mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def q_conj(q: Quat) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def q_normalize(q: Sequence[float]) -> Quat:
    n = math.sqrt(sum(c * c for c in q))
    if n < EPS:
        raise ValueError("rotation quaternion has zero length")
    w, x, y, z = (c / n for c in q)
    if w < 0:  # one canonical sign, so equal rotations print the same
        w, x, y, z = -w, -x, -y, -z
    return (w, x, y, z)


def q_rotate(q: Quat, v: Vec) -> Vec:
    w, x, y, z = q
    # v' = v + 2w(u x v) + 2u x (u x v), u = (x, y, z)
    u = (x, y, z)
    t = v_scale(v_cross(u, v), 2.0)
    return v_add(v_add(v, v_scale(t, w)), v_cross(u, t))


def q_axis_angle(axis: Vec, degrees: float) -> Quat:
    ax = v_unit(axis)
    half = math.radians(degrees) / 2.0
    s = math.sin(half)
    return q_normalize((math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s))


def q_from_euler(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> Quat:
    """Degrees, applied in the order x, then y, then z (fixed axes)."""
    q = q_axis_angle((1, 0, 0), rx)
    q = q_mul(q_axis_angle((0, 1, 0), ry), q)
    return q_normalize(q_mul(q_axis_angle((0, 0, 1), rz), q))


def q_to_matrix(q: Quat) -> Tuple[Vec, Vec, Vec]:
    """Rows of the 3x3 rotation matrix."""
    w, x, y, z = q
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))


def q_from_matrix(m: Sequence[Sequence[float]]) -> Quat:
    """From a 3x3 rotation matrix given as rows (Shepperd's method)."""
    (m00, m01, m02), (m10, m11, m12), (m20, m21, m22) = m
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        q = ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        q = ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        q = ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
    return q_normalize(q)


def q_from_axes(z_axis: Vec, x_hint: Vec) -> Quat:
    """The rotation whose local z is ``z_axis`` and whose local x is as close to ``x_hint`` as possible."""
    z = v_unit(z_axis)
    x = v_sub(x_hint, v_scale(z, v_dot(x_hint, z)))
    if v_norm(x) < 1e-6:
        raise ValueError("x_hint is parallel to z_axis")
    x = v_unit(x)
    y = v_cross(z, x)
    return q_from_matrix(((x[0], y[0], z[0]), (x[1], y[1], z[1]), (x[2], y[2], z[2])))


def q_angle_deg(a: Quat, b: Quat) -> float:
    """The smallest rotation angle taking ``a`` to ``b``, in degrees (0..180)."""
    d = abs(sum(x * y for x, y in zip(a, b)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def axis_of(q: Quat, local_axis: Vec) -> Vec:
    """Where a local axis points after the rotation."""
    return q_rotate(q, local_axis)


# --------------------------------------------------------------------- poses

@dataclass(frozen=True)
class Pose:
    p: Vec = (0.0, 0.0, 0.0)
    q: Quat = IDENTITY_Q

    def __mul__(self, other: "Pose") -> "Pose":
        return Pose(v_add(self.p, q_rotate(self.q, other.p)), q_normalize(q_mul(self.q, other.q)))

    def inverse(self) -> "Pose":
        qi = q_conj(self.q)
        return Pose(v_scale(q_rotate(qi, self.p), -1.0), q_normalize(qi))

    def apply(self, v: Vec) -> Vec:
        return v_add(self.p, q_rotate(self.q, v))

    def to_dict(self, digits: int = 3) -> dict:
        return {"position": [round(c, digits) + 0.0 for c in self.p],
                "rotation": [round(c, 6) + 0.0 for c in self.q]}

    @classmethod
    def from_dict(cls, d: dict, what: str = "pose") -> "Pose":
        """{"position": [x, y, z], "rotation": [w, x, y, z]} or "euler_deg": [rx, ry, rz]."""
        if not isinstance(d, dict):
            raise ValueError(f"{what}: expected an object")
        p = vec(d.get("position", (0, 0, 0)), f"{what}.position")
        if d.get("rotation") is not None:
            r = [float(c) for c in d["rotation"]]
            if len(r) != 4:
                raise ValueError(f"{what}.rotation: expected a quaternion [w, x, y, z]")
            q = q_normalize(r)
        elif d.get("euler_deg") is not None:
            q = q_from_euler(*vec(d["euler_deg"], f"{what}.euler_deg"))
        else:
            q = IDENTITY_Q
        return cls(p, q)


def distance(a: Pose, b: Pose) -> float:
    return v_norm(v_sub(a.p, b.p))
