"""Where every part sits, worked out from the joints alone, and whether the result can be built.

Positions are never typed in by hand or by a model: the ground part is put on the table, and
every other part is placed by snapping one of its connectors onto a connector of a part that is
already placed. Deterministic, so the same assembly always gives the same geometry.

``solve(assembly, through_step)`` places what exists after that step and reports:
  * floating        a part that no joint made so far connects to the ground part      (error)
  * loop_mismatch   two joint paths put the same part in different places              (error)
  * collision       two parts occupy the same space (directly joined parts are exempt,
                    since pegs, dowels and studs go into their partner)                (error)
  * below_table     part of the build is under the table surface                       (error)
  * connector_reused  one connector used by two joints (faces and generic excepted)    (error)
  * overhang      in the finished build, a part rests on others but its centre is not
                  above them (a roof hanging off the walls)                          (warning)
``check_assembly`` runs it for every step and reports each problem once, at the first step it appears.

Collision uses each part's bounding box (a cylinder or ball is checked as its box), which is
stricter than reality, like jarvis_vision.solid. There is no physics: no tipping, no forces.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .model import Assembly, Joint
from .pose import Pose, Vec, q_axis_angle, q_angle_deg, q_mul, q_rotate, q_to_matrix, v_dot, v_norm, v_sub

CONTACT_MARGIN_MM = 0.5     # parts may touch, and overlap this much, before it counts as a collision
LOOP_TOLERANCE_MM = 0.5
LOOP_TOLERANCE_DEG = 1.0
_SHARED_OK = {"face", "generic"}

_FLIP = q_axis_angle((1, 0, 0), 180)


@dataclass
class Issue:
    severity: str               # "error" | "warning"
    code: str
    message: str
    parts: Tuple[str, ...] = ()
    step: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        out = {"severity": self.severity, "code": self.code, "message": self.message, "parts": list(self.parts)}
        if self.step is not None:
            out["step"] = self.step
        return out


@dataclass
class Solution:
    step: int
    poses: Dict[str, Pose]                      # world pose of every part that could be placed
    issues: List[Issue] = field(default_factory=list)
    tree: Dict[str, Tuple[str, str]] = field(default_factory=dict)   # part -> (parent part, joint id)

    @property
    def errors(self) -> List[Issue]:
        return [i for i in self.issues if i.severity == "error"]


# ------------------------------------------------------------------ mating

def mate_offset(joint: Joint) -> Pose:
    """B's connector frame, seen from A's: ``gap_mm`` away, leaned ``tilt_deg`` toward A's y axis,
    turned ``angle_deg`` about the (leaned) axis, and facing A."""
    turn = q_mul(q_axis_angle((0, 0, 1), joint.angle_deg), _FLIP)
    if joint.tilt_deg:
        turn = q_mul(q_axis_angle((1, 0, 0), -joint.tilt_deg), turn)
    return Pose((0.0, 0.0, joint.gap_mm), turn)


def place_b(assembly: Assembly, joint: Joint, pose_a: Pose) -> Pose:
    fa, fb = assembly.connector(joint.a).frame, assembly.connector(joint.b).frame
    return pose_a * fa * mate_offset(joint) * fb.inverse()


def place_a(assembly: Assembly, joint: Joint, pose_b: Pose) -> Pose:
    fa, fb = assembly.connector(joint.a).frame, assembly.connector(joint.b).frame
    return pose_b * fb * mate_offset(joint).inverse() * fa.inverse()


def ground_pose(assembly: Assembly) -> Pose:
    if assembly.ground_pose is not None:
        return assembly.ground_pose
    return Pose((0.0, 0.0, assembly.definition_of(assembly.ground).size_mm[2] / 2))


def joint_error(assembly: Assembly, joint: Joint, pose_a: Pose, pose_b: Pose) -> Tuple[float, float]:
    """How far B is from where the joint says it should be: (mm, degrees)."""
    want = place_b(assembly, joint, pose_a)
    if joint.kind == "revolute":   # any turn about the connector axis is allowed: compare the axis only
        fb = assembly.connector(joint.b).frame
        actual, wanted = pose_b * fb, want * fb
        za, zw = q_rotate(actual.q, (0, 0, 1)), q_rotate(wanted.q, (0, 0, 1))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, v_dot(za, zw)))))
        return v_norm(v_sub(actual.p, wanted.p)), ang
    return v_norm(v_sub(want.p, pose_b.p)), q_angle_deg(want.q, pose_b.q)


# --------------------------------------------------------------- geometry

def corners(size: Vec, pose: Pose) -> List[Vec]:
    hx, hy, hz = (s / 2 for s in size)
    return [pose.apply((sx * hx, sy * hy, sz * hz)) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]


def _axes(pose: Pose) -> List[Vec]:
    m = q_to_matrix(pose.q)
    return [(m[0][i], m[1][i], m[2][i]) for i in range(3)]


def boxes_overlap(size_a: Vec, pose_a: Pose, size_b: Vec, pose_b: Pose, margin: float = CONTACT_MARGIN_MM) -> bool:
    """Separating-axis test on two oriented boxes. Touching, or overlapping by less than
    ``margin`` along some axis, is not an overlap."""
    A, B = _axes(pose_a), _axes(pose_b)
    ha, hb = [s / 2 for s in size_a], [s / 2 for s in size_b]
    d = v_sub(pose_b.p, pose_a.p)
    candidates = A + B
    for a in A:
        for b in B:
            c = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
            n = v_norm(c)
            if n > 1e-6:
                candidates.append((c[0] / n, c[1] / n, c[2] / n))
    for axis in candidates:
        ra = sum(h * abs(v_dot(u, axis)) for h, u in zip(ha, A))
        rb = sum(h * abs(v_dot(u, axis)) for h, u in zip(hb, B))
        if abs(v_dot(d, axis)) >= ra + rb - margin:
            return False
    return True


def bounds(assembly: Assembly, poses: Dict[str, Pose]) -> Optional[Tuple[Vec, Vec]]:
    pts = [c for iid, p in poses.items() for c in corners(assembly.definition_of(iid).size_mm, p)]
    if not pts:
        return None
    lo = tuple(min(p[i] for p in pts) for i in range(3))
    hi = tuple(max(p[i] for p in pts) for i in range(3))
    return lo, hi  # type: ignore[return-value]


def _span(assembly: Assembly, iid: str, pose: Pose) -> str:
    """'(x -32..32, y 8..24, z 3..13 mm)': where a part is, so a model can see why two parts clash."""
    pts = corners(assembly.definition_of(iid).size_mm, pose)
    rng = [(min(p[i] for p in pts), max(p[i] for p in pts)) for i in range(3)]
    return "(" + ", ".join(f"{n} {lo:.0f}..{hi:.0f}" for n, (lo, hi) in zip("xyz", rng)) + " mm)"


# ------------------------------------------------------------------ solve

def solve(assembly: Assembly, through_step: Optional[int] = None) -> Solution:
    step = len(assembly.steps) if through_step is None else through_step
    present = assembly.added_by(step)
    made = [assembly.joints[j] for j in assembly.joints_by(step)]
    sol = Solution(step=step, poses={})
    if not present:
        return sol

    adjacency: Dict[str, List[Joint]] = {i: [] for i in present}
    for j in made:
        adjacency[j.a.part].append(j)
        adjacency[j.b.part].append(j)

    # Breadth-first from the ground part, in step order, so the tree follows how it is built.
    sol.poses[assembly.ground] = ground_pose(assembly)
    used: Set[str] = set()
    queue = deque([assembly.ground])
    while queue:
        cur = queue.popleft()
        for j in adjacency[cur]:
            other = j.b.part if j.a.part == cur else j.a.part
            if other in sol.poses:
                continue
            sol.poses[other] = place_b(assembly, j, sol.poses[cur]) if j.a.part == cur \
                else place_a(assembly, j, sol.poses[cur])
            sol.tree[other] = (cur, j.id)
            used.add(j.id)
            queue.append(other)

    for iid in present:
        if iid not in sol.poses:
            sol.issues.append(Issue("error", "floating",
                                    f"{assembly.label(iid)} is not attached to the rest of the build by any joint made so far",
                                    (iid,)))

    for j in made:
        if j.id in used or j.a.part not in sol.poses or j.b.part not in sol.poses:
            continue
        mm, deg = joint_error(assembly, j, sol.poses[j.a.part], sol.poses[j.b.part])
        if mm > LOOP_TOLERANCE_MM or deg > LOOP_TOLERANCE_DEG:
            sol.issues.append(Issue(
                "error", "loop_mismatch",
                f"joint {j.id} ({j.a} to {j.b}) cannot close: the other joints already put "
                f"{assembly.label(j.b.part)} {mm:.1f} mm and {deg:.0f} degrees away from where it would need to be",
                (j.a.part, j.b.part)))

    seen_conn: Dict[Tuple[str, str], str] = {}
    for j in made:
        for e in (j.a, j.b):
            if assembly.connector(e).type in _SHARED_OK:
                continue
            key = (e.part, e.connector)
            if key in seen_conn:
                sol.issues.append(Issue("error", "connector_reused",
                                        f"{e} is used by both joint {seen_conn[key]} and joint {j.id}", (e.part,)))
            else:
                seen_conn[key] = j.id

    joined = {frozenset((j.a.part, j.b.part)) for j in made}
    placed = [i for i in present if i in sol.poses]
    for k, a in enumerate(placed):
        da = assembly.definition_of(a)
        for b in placed[k + 1:]:
            if frozenset((a, b)) in joined:
                continue
            if boxes_overlap(da.size_mm, sol.poses[a], assembly.definition_of(b).size_mm, sol.poses[b]):
                sol.issues.append(Issue("error", "collision",
                                        f"{assembly.label(a)} {_span(assembly, a, sol.poses[a])} and {assembly.label(b)} "
                                        f"{_span(assembly, b, sol.poses[b])} occupy the same space", (a, b)))
        low = min(c[2] for c in corners(da.size_mm, sol.poses[a]))
        if low < -CONTACT_MARGIN_MM:
            sol.issues.append(Issue("error", "below_table",
                                    f"{assembly.label(a)} reaches {abs(low):.0f} mm below the table surface", (a,)))
    return sol


def _aabb(assembly: Assembly, iid: str, pose: Pose) -> Tuple[Vec, Vec]:
    pts = corners(assembly.definition_of(iid).size_mm, pose)
    return (tuple(min(p[i] for p in pts) for i in range(3)),  # type: ignore[return-value]
            tuple(max(p[i] for p in pts) for i in range(3)))


def overhangs(assembly: Assembly, sol: Solution, slack: float = 1.0) -> List[Issue]:
    """Parts resting on others whose centre is not above anything holding them up (a roof that
    hangs off the walls). Parts held only from the side (shelves) are not judged. A warning: studs,
    screws or glue may still hold it, but it is usually a misplaced joint."""
    boxes = {iid: _aabb(assembly, iid, p) for iid, p in sol.poses.items()}
    out: List[Issue] = []
    for iid, (lo, hi) in boxes.items():
        if iid == assembly.ground or lo[2] <= CONTACT_MARGIN_MM:
            continue
        regions, under = [], []
        for other, (olo, ohi) in boxes.items():
            if other == iid or abs(ohi[2] - lo[2]) > slack:
                continue
            x0, x1 = max(lo[0], olo[0]), min(hi[0], ohi[0])
            y0, y1 = max(lo[1], olo[1]), min(hi[1], ohi[1])
            if x1 - x0 > slack and y1 - y0 > slack:
                regions.append((x0, x1, y0, y1))
                under.append(other)
        if not regions:
            continue
        cx, cy = sol.poses[iid].p[0], sol.poses[iid].p[1]
        if not (min(r[0] for r in regions) - slack <= cx <= max(r[1] for r in regions) + slack
                and min(r[2] for r in regions) - slack <= cy <= max(r[3] for r in regions) + slack):
            names = ", ".join(assembly.label(u) for u in under)
            out.append(Issue("warning", "overhang",
                             f"{assembly.label(iid)} hangs off {names}: its centre is not above the parts it rests on",
                             (iid,)))
    return out


@dataclass
class Report:
    ok: bool
    issues: List[Issue]
    solution: Solution          # the finished build

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "issues": [i.to_dict() for i in self.issues]}

    def summary(self) -> str:
        if self.ok and not self.issues:
            return "The assembly is consistent: every part is attached, nothing overlaps."
        return "\n".join(f"- [{i.severity}] step {i.step}: {i.message}" for i in self.issues)


def check_assembly(assembly: Assembly) -> Report:
    """Solve every step; each problem is reported once, at the first step it appears."""
    seen: Set[Tuple[str, Tuple[str, ...]]] = set()
    issues: List[Issue] = []
    last: Optional[Solution] = None
    for s in assembly.steps:
        last = solve(assembly, s.index)
        for issue in last.issues:
            key = (issue.code, tuple(sorted(issue.parts)))
            if key in seen:
                continue
            seen.add(key)
            issue.step = s.index
            issues.append(issue)
    assert last is not None
    added = assembly.step_of_instance()
    for issue in overhangs(assembly, last):
        issue.step = added[issue.parts[0]]
        issues.append(issue)
    return Report(ok=not any(i.severity == "error" for i in issues), issues=issues, solution=last)


__all__ = ["Issue", "Solution", "Report", "solve", "check_assembly", "place_b", "place_a", "mate_offset",
           "ground_pose", "joint_error", "boxes_overlap", "corners", "bounds", "overhangs"]
