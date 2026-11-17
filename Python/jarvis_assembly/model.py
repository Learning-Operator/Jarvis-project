"""The assembly graph: a static 3D build as parts, connectors, joints and ordered steps.

    PartDefinition   one kind of part (shared): shape and size in mm, connectors, symmetry
    PartInstance     one physical part in the build, pointing at a definition
    Joint            an edge: connector of part A mated to connector of part B
    AssemblyStep     which instances appear and which joints are made in this step
    Assembly         all of the above, plus the "ground" part that rests on the table

Geometry conventions (all in millimetres, z up):
  * A part's own frame has its origin at the centre of its bounding box; ``size_mm`` is the
    box's extent along the part's x, y and z. A cylinder's axis is the part's z.
  * A connector is a frame on the part: its origin is the contact point and its z axis points
    OUT of the part (the direction a mating part comes from). Its x axis fixes the twist.
  * Mating B's connector to A's connector puts the two connector origins together with the
    z axes facing each other, then turns B by ``angle_deg`` about A's connector axis. ``tilt_deg`` first
    leans B over about A's connector x axis, toward its y axis (on a top face: positive leans back, +y).

Connectors can be given by a face of the bounding box (top, bottom, left, right, front, back)
plus an offset, so a model does not have to write rotation maths:
    {"name": "top_left", "type": "hole", "face": "top", "offset_mm": [-150, 0, 0]}
A ``pattern`` repeats a connector on a grid centred on that point, named name_i_j:
    {"name": "stud", "type": "stud", "face": "top", "pattern": {"count": [2, 4], "pitch_mm": [8, 8]}}
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .pose import (
    IDENTITY_Q, Pose, Quat, Vec, q_angle_deg, q_axis_angle, q_conj, q_from_axes, q_mul, q_normalize,
    q_rotate, v_add, v_dot, v_norm, v_scale, vec,
)

SCHEMA = "jarvis.assembly/1"
SHAPES = ("box", "cylinder", "sphere")
CATEGORIES = ("lego", "furniture", "cad", "mechanical", "other")
JOINT_KINDS = ("rigid", "revolute")
MAX_PARTS = 200
MAX_STEPS = 60
_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")

# Which connector types may mate. "face" and "generic" are the loose ends for parts that only touch.
_MATES = {
    ("stud", "antistud"), ("peg", "hole"), ("dowel", "hole"), ("pin", "hole"), ("pin", "socket"),
    ("screw", "hole"), ("screw", "threaded_hole"), ("bolt", "hole"), ("bolt", "nut"),
    ("axle", "axle_hole"), ("tab", "slot"), ("face", "face"), ("rail", "groove"), ("hinge", "hinge"),
}
CONNECTOR_TYPES = tuple(sorted({t for pair in _MATES for t in pair} | {"generic"}))

# Default allowed error when a real part is compared against the model, by connector type.
DEFAULT_TOLERANCE = {"stud": (1.5, 5.0), "antistud": (1.5, 5.0), "face": (5.0, 5.0)}
FALLBACK_TOLERANCE = (3.0, 5.0)

FACES: Dict[str, Vec] = {
    "top": (0, 0, 1), "bottom": (0, 0, -1), "right": (1, 0, 0),
    "left": (-1, 0, 0), "back": (0, 1, 0), "front": (0, -1, 0),
}


class AssemblyFormatError(ValueError):
    """The data does not describe a valid assembly. The message says where."""


def types_mate(a: str, b: str) -> bool:
    return "generic" in (a, b) or (a, b) in _MATES or (b, a) in _MATES


def _check_id(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _ID.match(value):
        raise AssemblyFormatError(f"{where}: expected an id of letters, digits, _ . or - (got {value!r})")
    return value


def _text(d: Dict[str, Any], key: str, where: str, required: bool = False) -> str:
    v = d.get(key)
    if v is None:
        v = ""
    if not isinstance(v, str):
        raise AssemblyFormatError(f"{where}{key}: expected text")
    v = v.strip()
    if required and not v:
        raise AssemblyFormatError(f"{where}{key}: must not be empty")
    return v


def _texts(d: Dict[str, Any], key: str, where: str) -> List[str]:
    v = d.get(key) or []
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise AssemblyFormatError(f"{where}{key}: expected a list of text")
    return [x.strip() for x in v if x.strip()]


def _objects(d: Dict[str, Any], key: str, where: str) -> List[Dict[str, Any]]:
    v = d.get(key) or []
    if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
        raise AssemblyFormatError(f"{where}{key}: expected a list of objects")
    return v


def _vec(v: Any, where: str) -> Vec:
    try:
        return vec(v, where)
    except (TypeError, ValueError):
        raise AssemblyFormatError(f"{where}: expected three numbers [x, y, z]") from None


def _number(v: Any, where: str, default: float) -> float:
    if v is None:
        return default
    try:
        out = float(v)
    except (TypeError, ValueError):
        raise AssemblyFormatError(f"{where}: expected a number") from None
    if not math.isfinite(out):
        raise AssemblyFormatError(f"{where}: expected a finite number")
    return out


# ------------------------------------------------------------------ symmetry

@dataclass(frozen=True)
class Symmetry:
    """Rotations (in the part's own frame) after which the part looks the same.

    ``rotations``: a finite set, always including the identity.
    ``spin_axis``: if set, any turn about this local axis also looks the same (round parts).
    ``full``: every orientation looks the same (a ball).
    """

    rotations: Tuple[Quat, ...] = (IDENTITY_Q,)
    spin_axis: Optional[Vec] = None
    full: bool = False
    spec: Any = "none"

    def angle_error(self, expected: Quat, observed: Quat) -> float:
        """Degrees between two orientations of this part, ignoring turns that look identical."""
        if self.full:
            return 0.0
        rel = q_mul(q_conj(expected), observed)    # observed, seen from the expected frame
        best = 180.0
        for s in self.rotations:
            r = q_normalize(q_mul(rel, q_conj(s)))
            if self.spin_axis is not None:
                turned = q_rotate(r, self.spin_axis)
                cos = max(-1.0, min(1.0, v_dot(turned, self.spin_axis)))
                err = math.degrees(math.acos(cos))
            else:
                err = q_angle_deg(IDENTITY_Q, r)
            best = min(best, err)
        return best


_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def _dihedral(size: Vec, shape: str) -> Symmetry:
    """What a plain box, cylinder or sphere of this size looks like it is symmetric under."""
    if shape == "sphere":
        return Symmetry(full=True, spec="auto")
    flips = [q_axis_angle(a, 180) for a in _AXES.values()]
    rots: List[Quat] = [IDENTITY_Q] + flips
    if shape == "cylinder":
        return Symmetry(tuple(rots), spin_axis=_AXES["z"], spec="auto")
    x, y, z = size
    close = lambda a, b: abs(a - b) <= 0.01 * max(a, b, 1e-6)
    for axis, (a, b) in (("z", (x, y)), ("x", (y, z)), ("y", (x, z))):
        if close(a, b):
            quarter = q_axis_angle(_AXES[axis], 90)
            rots += [q_normalize(q_mul(quarter, r)) for r in list(rots)]
    unique: List[Quat] = []
    for r in rots:
        if all(q_angle_deg(r, u) > 1e-3 for u in unique):
            unique.append(r)
    return Symmetry(tuple(unique), spec="auto")


def parse_symmetry(spec: Any, size: Vec, shape: str, where: str) -> Symmetry:
    if spec in (None, "auto"):
        return _dihedral(size, shape)
    if spec == "none":
        return Symmetry(spec="none")
    if spec == "full":
        return Symmetry(full=True, spec="full")
    if isinstance(spec, dict):
        axis_name = spec.get("axis", "z")
        if axis_name not in _AXES:
            raise AssemblyFormatError(f"{where}symmetry.axis: must be x, y or z")
        fold = int(_number(spec.get("fold"), f"{where}symmetry.fold", 1))
        axis = _AXES[axis_name]
        if fold == 0:
            return Symmetry(spin_axis=axis, spec=dict(spec))
        if fold < 1 or fold > 24:
            raise AssemblyFormatError(f"{where}symmetry.fold: must be 0 (any turn) or 1 to 24")
        return Symmetry(tuple(q_axis_angle(axis, 360.0 * k / fold) for k in range(fold)), spec=dict(spec))
    raise AssemblyFormatError(f"{where}symmetry: use \"auto\", \"none\", \"full\" or {{\"axis\": \"z\", \"fold\": n}}")


# ---------------------------------------------------------------- connectors

@dataclass(frozen=True)
class Connector:
    name: str
    type: str
    frame: Pose               # in the part's own frame; z points out of the part
    face: str = ""            # the face it was declared on, for descriptions

    def to_dict(self) -> Dict[str, Any]:
        z = q_rotate(self.frame.q, (0, 0, 1))
        x = q_rotate(self.frame.q, (1, 0, 0))
        out = {"name": self.name, "type": self.type,
               "position_mm": [round(c, 3) + 0.0 for c in self.frame.p],
               "normal": [round(c, 6) + 0.0 for c in z], "x_axis": [round(c, 6) + 0.0 for c in x]}
        if self.face:
            out["face"] = self.face
        return out


def _face_point(size: Vec, face: str) -> Vec:
    n = FACES[face]
    return (n[0] * size[0] / 2, n[1] * size[1] / 2, n[2] * size[2] / 2)


def default_x_axis(normal: Vec) -> Vec:
    """Twist reference for a connector: the part's x for up/down-facing ones, its z otherwise."""
    return (1.0, 0.0, 0.0) if abs(normal[2]) > 0.9 else (0.0, 0.0, 1.0)


def parse_connectors(d: Dict[str, Any], size: Vec, where: str) -> List[Connector]:
    """One connector entry, expanded if it has a pattern."""
    name = _check_id(d.get("name"), f"{where}name")
    ctype = _text(d, "type", where) or "generic"
    if ctype not in CONNECTOR_TYPES:
        raise AssemblyFormatError(f"{where}type: unknown connector type {ctype!r}; use one of {list(CONNECTOR_TYPES)}")
    face = _text(d, "face", where)
    if face and face not in FACES:
        raise AssemblyFormatError(f"{where}face: must be one of {list(FACES)}")
    if d.get("position_mm") is not None:     # explicit wins; "face" then only labels it (as to_dict writes)
        origin = _vec(d["position_mm"], f"{where}position_mm")
        normal = _vec(d.get("normal", (0, 0, 1)), f"{where}normal")
        if v_norm(normal) < 1e-9:
            raise AssemblyFormatError(f"{where}normal: must not be zero")
    elif face:
        normal = FACES[face]
        origin = v_add(_face_point(size, face), _vec(d.get("offset_mm", (0, 0, 0)), f"{where}offset_mm"))
    else:
        raise AssemblyFormatError(f"{where}: give either a face (plus optional offset_mm) or position_mm and normal")
    x_hint = _vec(d["x_axis"], f"{where}x_axis") if d.get("x_axis") is not None else default_x_axis(normal)
    try:
        q = q_from_axes(normal, x_hint)
    except ValueError:
        try:
            q = q_from_axes(normal, default_x_axis(normal))
        except ValueError:
            q = q_from_axes(normal, (0.0, 1.0, 0.0))
    pattern = d.get("pattern")
    if not pattern:
        return [Connector(name, ctype, Pose(origin, q), face)]
    if not isinstance(pattern, dict):
        raise AssemblyFormatError(f"{where}pattern: expected an object")
    count = pattern.get("count", [1, 1])
    pitch = pattern.get("pitch_mm", [0, 0])
    if not (isinstance(count, list) and len(count) == 2 and isinstance(pitch, list) and len(pitch) == 2):
        raise AssemblyFormatError(f"{where}pattern: needs count [nx, ny] and pitch_mm [px, py]")
    nx, ny = (int(_number(c, f"{where}pattern.count", 1)) for c in count)
    px, py = (_number(p, f"{where}pattern.pitch_mm", 0) for p in pitch)
    if nx < 1 or ny < 1 or nx * ny > 400:
        raise AssemblyFormatError(f"{where}pattern.count: each at least 1, at most 400 in total")
    ux, uy = q_rotate(q, (1, 0, 0)), q_rotate(q, (0, 1, 0))
    out = []
    for i in range(nx):
        for j in range(ny):
            off = v_add(v_scale(ux, (i - (nx - 1) / 2) * px), v_scale(uy, (j - (ny - 1) / 2) * py))
            out.append(Connector(f"{name}_{i}_{j}", ctype, Pose(v_add(origin, off), q), face))
    return out


# ------------------------------------------------------------ the main types

@dataclass
class PartDefinition:
    id: str
    name: str
    shape: str
    size_mm: Vec
    connectors: Dict[str, Connector]
    symmetry: Symmetry
    category: str = ""
    material: str = ""
    color: str = ""
    notes: str = ""

    def connector(self, name: str) -> Connector:
        return self.connectors[name]

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id, "name": self.name, "shape": self.shape,
            "size_mm": [round(c, 3) + 0.0 for c in self.size_mm],
            "connectors": [c.to_dict() for c in self.connectors.values()],
            "symmetry": self.symmetry.spec,
        }
        for key in ("category", "material", "color", "notes"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any], where: str) -> "PartDefinition":
        pid = _check_id(d.get("id"), f"{where}id")
        shape = _text(d, "shape", where) or "box"
        if shape not in SHAPES:
            raise AssemblyFormatError(f"{where}shape: must be one of {list(SHAPES)}")
        size = _vec(d.get("size_mm"), f"{where}size_mm")
        if min(size) <= 0:
            raise AssemblyFormatError(f"{where}size_mm: every size must be above 0")
        connectors: Dict[str, Connector] = {}
        for i, c in enumerate(_objects(d, "connectors", where)):
            for conn in parse_connectors(c, size, f"{where}connectors[{i}]."):
                if conn.name in connectors:
                    raise AssemblyFormatError(f"{where}connectors: two connectors are named {conn.name!r}")
                connectors[conn.name] = conn
        return cls(
            id=pid, name=_text(d, "name", where) or pid.replace("_", " "), shape=shape, size_mm=size,
            connectors=connectors, symmetry=parse_symmetry(d.get("symmetry"), size, shape, where),
            category=_text(d, "category", where), material=_text(d, "material", where),
            color=_text(d, "color", where), notes=_text(d, "notes", where),
        )


@dataclass
class PartInstance:
    id: str
    part: str                   # PartDefinition id
    label: str = ""
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"id": self.id, "part": self.part}
        if self.label:
            out["label"] = self.label
        if self.attributes:
            out["attributes"] = dict(self.attributes)
        return out


@dataclass(frozen=True)
class End:
    part: str                   # PartInstance id
    connector: str

    def __str__(self) -> str:
        return f"{self.part}.{self.connector}"


@dataclass
class Joint:
    id: str
    a: End                      # the part already in place (or either, for a loop)
    b: End                      # the part being attached
    kind: str = "rigid"         # rigid | revolute (may turn about the connector axis)
    angle_deg: float = 0.0      # turn of B about A's connector axis
    gap_mm: float = 0.0         # distance left between the two connector origins
    hardware: List[Dict[str, Any]] = field(default_factory=list)   # [{"name": "8 mm dowel", "count": 2}]
    tolerance: Optional[Tuple[float, float]] = None                 # (mm, degrees) for camera checks
    note: str = ""
    tilt_deg: float = 0.0       # lean of B about A's connector x axis (toward its y axis)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id, "a": {"part": self.a.part, "connector": self.a.connector},
            "b": {"part": self.b.part, "connector": self.b.connector}, "kind": self.kind,
            "angle_deg": self.angle_deg,
        }
        if self.gap_mm:
            out["gap_mm"] = self.gap_mm
        if self.tilt_deg:
            out["tilt_deg"] = self.tilt_deg
        if self.hardware:
            out["hardware"] = [dict(h) for h in self.hardware]
        if self.tolerance:
            out["tolerance"] = {"position_mm": self.tolerance[0], "angle_deg": self.tolerance[1]}
        if self.note:
            out["note"] = self.note
        return out


@dataclass
class AssemblyStep:
    index: int
    title: str
    instruction: str
    adds: List[str] = field(default_factory=list)       # PartInstance ids placed in this step
    joints: List[str] = field(default_factory=list)     # Joint ids made in this step
    expected_result: str = ""
    common_mistakes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"index": self.index, "title": self.title, "instruction": self.instruction,
                "adds": list(self.adds), "joints": list(self.joints),
                "expected_result": self.expected_result, "common_mistakes": list(self.common_mistakes)}


@dataclass
class Assembly:
    id: str
    name: str
    parts: Dict[str, PartDefinition]
    instances: Dict[str, PartInstance]
    joints: Dict[str, Joint]
    steps: List[AssemblyStep]
    ground: str                                   # PartInstance id that rests on the table
    ground_pose: Optional[Pose] = None            # None: centred at the origin, sitting on z = 0
    category: str = "other"
    description: str = ""
    tools: List[str] = field(default_factory=list)
    safety_notes: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    # ---------------------------------------------------------------- lookups

    def definition_of(self, instance_id: str) -> PartDefinition:
        return self.parts[self.instances[instance_id].part]

    def connector(self, end: End) -> Connector:
        return self.definition_of(end.part).connectors[end.connector]

    def label(self, instance_id: str) -> str:
        inst = self.instances[instance_id]
        return inst.label or self.parts[inst.part].name

    def step(self, index: int) -> AssemblyStep:
        return self.steps[index - 1]

    def added_by(self, step: int) -> List[str]:
        return [i for s in self.steps[:step] for i in s.adds]

    def joints_by(self, step: int) -> List[str]:
        return [j for s in self.steps[:step] for j in s.joints]

    def step_of_instance(self) -> Dict[str, int]:
        return {i: s.index for s in self.steps for i in s.adds}

    def step_of_joint(self) -> Dict[str, int]:
        return {j: s.index for s in self.steps for j in s.joints}

    def bill_of_materials(self) -> List[Dict[str, Any]]:
        """Parts by definition with counts, then loose hardware named in joints."""
        counts: Dict[str, int] = {}
        for inst in self.instances.values():
            counts[inst.part] = counts.get(inst.part, 0) + 1
        rows: List[Dict[str, Any]] = []
        for pid, n in counts.items():
            d = self.parts[pid]
            row = {"part": pid, "name": d.name, "count": n, "size_mm": [round(c, 1) for c in d.size_mm]}
            if d.material:
                row["material"] = d.material
            rows.append(row)
        hardware: Dict[str, int] = {}
        for j in self.joints.values():
            for h in j.hardware:
                hardware[h["name"]] = hardware.get(h["name"], 0) + int(h.get("count", 1))
        rows += [{"hardware": name, "count": n} for name, n in hardware.items()]
        return rows

    # ----------------------------------------------------------- (de)serialise

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "schema": SCHEMA, "id": self.id, "name": self.name, "category": self.category,
            "units": "mm", "description": self.description,
            "parts": [p.to_dict() for p in self.parts.values()],
            "instances": [i.to_dict() for i in self.instances.values()],
            "joints": [j.to_dict() for j in self.joints.values()],
            "steps": [s.to_dict() for s in self.steps],
            "ground": {"part": self.ground},
            "tools": list(self.tools), "safety_notes": list(self.safety_notes),
            "assumptions": list(self.assumptions),
        }
        if self.ground_pose is not None:
            out["ground"]["pose"] = self.ground_pose.to_dict()
        if self.meta:
            out["meta"] = dict(self.meta)
        return out

    @classmethod
    def from_dict(cls, d: Any) -> "Assembly":
        """Parse and check every reference. Geometry (collisions, loops) is checked by ``solve``."""
        if not isinstance(d, dict):
            raise AssemblyFormatError("expected a JSON object at the top level")
        if d.get("units", "mm") != "mm":
            raise AssemblyFormatError("units: only millimetres (\"mm\") are supported")
        category = _text(d, "category", "") or "other"
        if category not in CATEGORIES:
            category = "other"

        parts: Dict[str, PartDefinition] = {}
        for i, p in enumerate(_objects(d, "parts", "")):
            defn = PartDefinition.from_dict(p, f"parts[{i}].")
            if defn.id in parts:
                raise AssemblyFormatError(f"parts[{i}].id: {defn.id!r} is used twice")
            parts[defn.id] = defn
        if not parts:
            raise AssemblyFormatError("parts: needs at least one part definition")

        instances: Dict[str, PartInstance] = {}
        for i, x in enumerate(_objects(d, "instances", "")):
            where = f"instances[{i}]."
            iid = _check_id(x.get("id"), f"{where}id")
            if iid in instances:
                raise AssemblyFormatError(f"{where}id: {iid!r} is used twice")
            part = x.get("part")
            if part not in parts:
                raise AssemblyFormatError(f"{where}part: {part!r} is not one of the part definitions")
            attrs = x.get("attributes") or {}
            if not isinstance(attrs, dict):
                raise AssemblyFormatError(f"{where}attributes: expected an object")
            instances[iid] = PartInstance(iid, part, _text(x, "label", where), dict(attrs))
        if not instances:
            raise AssemblyFormatError("instances: needs at least one part instance")
        if len(instances) > MAX_PARTS:
            raise AssemblyFormatError(f"instances: at most {MAX_PARTS} parts, got {len(instances)}")

        def end(v: Any, where: str) -> End:
            if not isinstance(v, dict):
                raise AssemblyFormatError(f"{where}: expected {{\"part\": instance id, \"connector\": name}}")
            iid, cname = v.get("part"), v.get("connector")
            if iid not in instances:
                raise AssemblyFormatError(f"{where}.part: {iid!r} is not an instance id")
            defn = parts[instances[iid].part]
            if cname not in defn.connectors:
                names = ", ".join(list(defn.connectors)[:12]) or "none"
                raise AssemblyFormatError(f"{where}.connector: {defn.id!r} has no connector {cname!r} (it has: {names})")
            return End(iid, cname)

        joints: Dict[str, Joint] = {}
        for i, j in enumerate(_objects(d, "joints", "")):
            where = f"joints[{i}]"
            jid = _check_id(j.get("id"), f"{where}.id")
            if jid in joints:
                raise AssemblyFormatError(f"{where}.id: {jid!r} is used twice")
            a, b = end(j.get("a"), f"{where}.a"), end(j.get("b"), f"{where}.b")
            if a.part == b.part:
                raise AssemblyFormatError(f"{where}: a part cannot be joined to itself")
            ta, tb = parts[instances[a.part].part].connectors[a.connector].type, \
                parts[instances[b.part].part].connectors[b.connector].type
            if not types_mate(ta, tb):
                raise AssemblyFormatError(f"{where}: a {ta!r} connector cannot mate with a {tb!r} connector")
            kind = _text(j, "kind", f"{where}.") or "rigid"
            if kind not in JOINT_KINDS:
                raise AssemblyFormatError(f"{where}.kind: must be one of {list(JOINT_KINDS)}")
            hardware = []
            for k, h in enumerate(_objects(j, "hardware", f"{where}.")):
                hname = _text(h, "name", f"{where}.hardware[{k}].", required=True)
                hardware.append({"name": hname, "count": max(1, int(_number(h.get("count"), f"{where}.hardware[{k}].count", 1)))})
            tol = j.get("tolerance")
            tolerance = None
            if isinstance(tol, dict):
                tolerance = (_number(tol.get("position_mm"), f"{where}.tolerance.position_mm", FALLBACK_TOLERANCE[0]),
                             _number(tol.get("angle_deg"), f"{where}.tolerance.angle_deg", FALLBACK_TOLERANCE[1]))
            joints[jid] = Joint(jid, a, b, kind, _number(j.get("angle_deg"), f"{where}.angle_deg", 0.0),
                                _number(j.get("gap_mm"), f"{where}.gap_mm", 0.0), hardware, tolerance,
                                _text(j, "note", f"{where}."),
                                tilt_deg=_number(j.get("tilt_deg"), f"{where}.tilt_deg", 0.0))

        raw_steps = _objects(d, "steps", "")
        if not raw_steps:
            raise AssemblyFormatError("steps: needs at least one step")
        if len(raw_steps) > MAX_STEPS:
            raise AssemblyFormatError(f"steps: at most {MAX_STEPS} steps, got {len(raw_steps)}")
        steps: List[AssemblyStep] = []
        placed: Dict[str, int] = {}
        made: Dict[str, int] = {}
        for i, s in enumerate(raw_steps, 1):
            where = f"steps[{i - 1}]."
            adds = s.get("adds") or []
            js = s.get("joints") or []
            if not isinstance(adds, list) or not isinstance(js, list):
                raise AssemblyFormatError(f"{where}: adds and joints must be lists of ids")
            for iid in adds:
                if iid not in instances:
                    raise AssemblyFormatError(f"{where}adds: {iid!r} is not an instance id")
                if iid in placed:
                    raise AssemblyFormatError(f"{where}adds: {iid!r} was already added in step {placed[iid]}")
                placed[iid] = i
            for jid in js:
                if jid not in joints:
                    raise AssemblyFormatError(f"{where}joints: {jid!r} is not a joint id")
                if jid in made:
                    raise AssemblyFormatError(f"{where}joints: {jid!r} was already made in step {made[jid]}")
                jt = joints[jid]
                for e in (jt.a, jt.b):
                    if e.part not in placed:
                        raise AssemblyFormatError(
                            f"{where}joints: {jid!r} uses {e.part!r} before any step adds it")
                made[jid] = i
            if not adds and not js:
                raise AssemblyFormatError(f"{where}: a step must add a part or make a joint")
            steps.append(AssemblyStep(
                index=i, title=_text(s, "title", where) or f"Step {i}",
                instruction=_text(s, "instruction", where, required=True),
                adds=list(adds), joints=list(js), expected_result=_text(s, "expected_result", where),
                common_mistakes=_texts(s, "common_mistakes", where)))
        missing = [i for i in instances if i not in placed]
        if missing:
            raise AssemblyFormatError(f"steps: these parts are never added: {', '.join(missing)}")
        unused = [j for j in joints if j not in made]
        if unused:
            raise AssemblyFormatError(f"steps: these joints are never made: {', '.join(unused)}")

        g = d.get("ground") or {}
        if not isinstance(g, dict):
            raise AssemblyFormatError("ground: expected {\"part\": instance id}")
        ground = g.get("part") or (steps[0].adds[0] if steps[0].adds else None)
        if ground not in instances:
            raise AssemblyFormatError(f"ground.part: {ground!r} is not an instance id")
        if placed[ground] != 1:
            raise AssemblyFormatError(f"ground.part: {ground!r} must be added in step 1")
        try:
            ground_pose = Pose.from_dict(g["pose"], "ground.pose") if g.get("pose") else None
        except ValueError as exc:
            raise AssemblyFormatError(str(exc)) from None
        meta = d.get("meta") or {}
        return cls(
            id=_check_id(d.get("id") or "assembly", "id"), name=_text(d, "name", "", required=True),
            parts=parts, instances=instances, joints=joints, steps=steps, ground=ground,
            ground_pose=ground_pose, category=category, description=_text(d, "description", ""),
            tools=_texts(d, "tools", ""), safety_notes=_texts(d, "safety_notes", ""),
            assumptions=_texts(d, "assumptions", ""), meta=dict(meta) if isinstance(meta, dict) else {},
        )


def tolerance_of(assembly: Assembly, joint: Joint) -> Tuple[float, float]:
    if joint.tolerance:
        return joint.tolerance
    types = {assembly.connector(joint.a).type, assembly.connector(joint.b).type}
    tols = [DEFAULT_TOLERANCE[t] for t in types if t in DEFAULT_TOLERANCE]
    return min(tols) if tols else FALLBACK_TOLERANCE


__all__ = [
    "SCHEMA", "SHAPES", "CATEGORIES", "CONNECTOR_TYPES", "JOINT_KINDS", "FACES", "AssemblyFormatError",
    "Symmetry", "Connector", "PartDefinition", "PartInstance", "End", "Joint", "AssemblyStep", "Assembly",
    "types_mate", "parse_symmetry", "parse_connectors", "default_x_axis", "tolerance_of",
]
