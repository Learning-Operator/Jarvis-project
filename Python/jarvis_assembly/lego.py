"""LEGO builds (jarvis_vision BuildSpec, domain "lego") as assembly graphs.

Every brick, plate or tile becomes a part definition with a stud connector on each top stud and
an anti-stud on each bottom one. Two parts that touch, one on top of the other, get one joint
(stud of the lower part to anti-stud of the upper part); the solver then confirms any further
contacts close up exactly, which catches impossible builds. Units: a stud is 8 mm, a plate 3.2 mm.

    assembly = from_buildspec(BuildSpec.from_dict(json.load(open("examples/builds/tiny_tower.json"))))

With ``baseplate=True`` (the default) a baseplate under the whole footprint is the ground part, as
on the camera demo's table; otherwise the lowest part of step 1 rests on the table.
Parts without box geometry (slopes, technic, ...) are left out and listed in ``assumptions``.
An entity's ``attributes`` may carry "id" and "label" to name the instance (the generator does).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from jarvis_vision.geometry import Box, box_of
from jarvis_vision.models import BuildSpec, Entity

from .model import Assembly
from .pose import Pose, q_axis_angle

STUD_MM = 8.0
PLATE_MM = 3.2
BASEPLATE = "baseplate"


def _definition(pid: str, name: str, nx: int, ny: int, height: float, studs_below: bool = True) -> Dict[str, Any]:
    conns = []
    for i in range(nx):
        for j in range(ny):
            x, y = (i - (nx - 1) / 2) * STUD_MM, (j - (ny - 1) / 2) * STUD_MM
            conns.append({"name": f"s_{i}_{j}", "type": "stud", "position_mm": [x, y, height / 2], "normal": [0, 0, 1]})
            if studs_below:
                conns.append({"name": f"a_{i}_{j}", "type": "antistud", "position_mm": [x, y, -height / 2],
                              "normal": [0, 0, -1]})
    return {"id": pid, "name": name, "shape": "box", "size_mm": [nx * STUD_MM, ny * STUD_MM, height],
            "category": "lego", "material": "ABS plastic", "connectors": conns, "symmetry": "auto"}


def _local_dims(box: Box) -> Tuple[int, int]:
    """(studs along the part's own x, along its own y): the long side is the part's x."""
    return max(box.dx, box.dy), min(box.dx, box.dy)


def _yaw(e: Entity, box: Box) -> float:
    o = (e.orientation or 0) % 360
    if box.dx == box.dy:
        return float(o - o % 90)
    return float(o)


def _pose(box: Box, yaw: float, base_top: float) -> Pose:
    cx, cy = (box.x0 + box.dx / 2) * STUD_MM, (box.y0 + box.dy / 2) * STUD_MM
    cz = base_top + (box.z0 + box.dz / 2) * PLATE_MM
    return Pose((cx, cy, cz), q_axis_angle((0, 0, 1), yaw))


def _stud_name(prefix: str, pose: Pose, nx: int, ny: int, wx: float, wy: float) -> str:
    lx, ly, _ = pose.inverse().apply((wx, wy, pose.p[2]))
    i, j = round(lx / STUD_MM + (nx - 1) / 2), round(ly / STUD_MM + (ny - 1) / 2)
    return f"{prefix}_{min(max(i, 0), nx - 1)}_{min(max(j, 0), ny - 1)}"


def from_buildspec(build: BuildSpec, baseplate: bool = True) -> Assembly:
    if build.domain != "lego":
        raise ValueError(f"only LEGO builds convert to an assembly this way, not {build.domain!r}")
    parts: Dict[str, Dict[str, Any]] = {}
    instances: List[Dict[str, Any]] = []
    placed: List[Tuple[str, Box, float, int, Tuple[int, int]]] = []  # (id, box, yaw, step, (nx, ny))
    skipped: List[str] = []
    counts: Dict[str, int] = {}
    for s in build.steps:
        for e in s.adds:
            box = box_of(e)
            if box is None:
                skipped.append(e.kind)
                continue
            nx, ny = _local_dims(box)
            pid = f"{box.family}_{ny}x{nx}"          # LEGO names put the short side first
            if pid not in parts:
                parts[pid] = _definition(pid, f"{box.family} {ny}x{nx}", nx, ny, box.dz * PLATE_MM,
                                         studs_below=True)
            counts[pid] = counts.get(pid, 0) + 1
            attrs = dict(e.attributes)
            iid = str(attrs.pop("id", "") or f"{pid}_{counts[pid]}")      # a designer may name its parts
            color = attrs.get("color", "")
            label = str(attrs.pop("label", "") or f"{color} {box.family} {ny}x{nx}".strip().replace("_", " "))
            instances.append({"id": iid, "part": pid, "label": label, "attributes": attrs})
            placed.append((iid, box, _yaw(e, box), s.index, (nx, ny)))
    if not placed:
        raise ValueError("the build has no parts with box geometry to convert")

    base_top = 0.0
    ground_pose: Optional[Pose] = None
    by_step: Dict[int, List[str]] = {s.index: [] for s in build.steps}
    if baseplate:
        x0 = min(b.x0 for _, b, _, _, _ in placed)
        y0 = min(b.y0 for _, b, _, _, _ in placed)
        x1 = max(b.x1 for _, b, _, _, _ in placed)
        y1 = max(b.y1 for _, b, _, _, _ in placed)
        nx, ny = x1 - x0, y1 - y0
        parts[BASEPLATE] = _definition(BASEPLATE, "baseplate", nx, ny, PLATE_MM, studs_below=False)
        instances.insert(0, {"id": BASEPLATE, "part": BASEPLATE, "label": "baseplate"})
        base_box = Box("plate", x0, y0, -1, nx, ny, 1)
        ground_pose = _pose(base_box, 0.0, PLATE_MM)          # its top surface at z = 3.2 mm
        base_top = PLATE_MM
        by_step[build.steps[0].index].append(BASEPLATE)
        placed_all = [(BASEPLATE, base_box, 0.0, build.steps[0].index, (nx, ny))] + placed
    else:
        placed_all = placed
    for iid, _, _, st, _ in placed:
        by_step[st].append(iid)

    poses = {iid: _pose(box, yaw, base_top) if iid != BASEPLATE else ground_pose
             for iid, box, yaw, _, _ in placed_all}
    joints: List[Dict[str, Any]] = []
    joint_step: Dict[int, List[str]] = {s.index: [] for s in build.steps}
    for lo_id, lo, lo_yaw, lo_step, (lnx, lny) in placed_all:
        for hi_id, hi, hi_yaw, hi_step, (hnx, hny) in placed_all:
            if lo_id == hi_id or hi.z0 != lo.z1 or lo.footprint_overlap(hi) == 0:
                continue
            cx = max(lo.x0, hi.x0) + 0.5     # centre of the first shared stud cell
            cy = max(lo.y0, hi.y0) + 0.5
            wx, wy = cx * STUD_MM, cy * STUD_MM
            jid = f"j{len(joints) + 1}"
            joints.append({
                "id": jid,
                "a": {"part": lo_id, "connector": _stud_name("s", poses[lo_id], lnx, lny, wx, wy)},
                "b": {"part": hi_id, "connector": _stud_name("a", poses[hi_id], hnx, hny, wx, wy)},
                "angle_deg": hi_yaw - lo_yaw,
                "note": f"{lo.footprint_overlap(hi)} studs in contact",
            })
            joint_step[max(lo_step, hi_step)].append(jid)

    steps = []
    for s in build.steps:
        adds, js = by_step[s.index], joint_step[s.index]
        if not adds and not js:
            continue
        steps.append({"index": len(steps) + 1, "title": f"Step {len(steps) + 1}", "instruction": s.instruction or "Add the parts.",
                      "adds": adds, "joints": js})
    data = {
        "id": build.build_id, "name": build.name, "category": "lego", "units": "mm",
        "description": f"Converted from the LEGO build {build.build_id}.",
        "parts": list(parts.values()), "instances": instances, "joints": joints, "steps": steps,
        "ground": {"part": instances[0]["id"] if baseplate else placed[0][0]},
        "assumptions": [f"Left out parts without simple box geometry: {', '.join(sorted(set(skipped)))}"] if skipped else [],
        "meta": {"source": "jarvis_vision BuildSpec", "build_id": build.build_id},
    }
    if not baseplate:
        data["ground"]["pose"] = poses[placed[0][0]].to_dict()
    return Assembly.from_dict(data)


__all__ = ["from_buildspec", "STUD_MM", "PLATE_MM"]
