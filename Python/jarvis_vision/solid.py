"""Arbitrary objects as simple 3D solids: the LEGO checker's ideas without the LEGO grid.

Every part is a box, cylinder or sphere with a size in centimetres. The sizes are TYPICAL sizes
for that kind of object (estimated, and editable by the person), not measurements. A design places
parts by giving the lowest corner of each part's bounding box (x, y) and the height of its underside
above the table (z), plus which direction its long side runs (axis x, y or z).

What is checked, deterministically, on the bounding boxes:
  * parts you have (counts by kind)                                   (error)
  * two parts occupy the same space                                  (error)
  * a part below the table                                            (error)
  * a part not connected to the table through touching faces         (error: floating)
  * a part whose centre is not over what supports it                 (error: unstable)
  * nothing underneath a part, only something beside it              (error: unsupported)
  * a ball or lying cylinder resting free, or a tall thin part       (warning: may roll / may tip)
  * a part placed before anything holds it up                        (warning: build order)
Only stacking and balancing is modelled: no glue, screws, tape, friction on slopes, bending or
leaning. Round parts are checked by their bounding box, which is stricter than reality. It is
not a physics simulation.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .designcheck import DesignReport, Issue
from .models import BuildSpec, Entity
from .perception import InventoryItem, normalize_name

EPS = 0.05          # cm
SHAPES = ("box", "cylinder", "sphere")
AXES = ("x", "y", "z")
_DIMS = re.compile(r"^\s*([\d.]+)\s*[x×]\s*([\d.]+)\s*[x×]\s*([\d.]+)\s*(?:cm)?\s*$", re.I)
MAX_CM = 300.0


def parse_dims(text: Any) -> Optional[Tuple[float, float, float]]:
    m = _DIMS.match(str(text or ""))
    if not m:
        return None
    d = tuple(float(g) for g in m.groups())
    return d if all(0.05 <= v <= MAX_CM for v in d) else None


def extents(shape: str, dims: Tuple[float, float, float], axis: str) -> Tuple[float, float, float]:
    """Size along (x, y, z) when the part's long side (dims[0]) runs along ``axis``."""
    l, w, h = dims
    if shape == "sphere":
        d = max(dims)
        return d, d, d
    if shape == "cylinder":
        w = h = max(w, h)
    return {"x": (l, w, h), "y": (w, l, h), "z": (w, h, l)}[axis]


@dataclass(frozen=True)
class Solid:
    kind: str
    shape: str
    x0: float
    y0: float
    z0: float
    dx: float
    dy: float
    dz: float

    @property
    def x1(self): return self.x0 + self.dx
    @property
    def y1(self): return self.y0 + self.dy
    @property
    def z1(self): return self.z0 + self.dz
    @property
    def center(self): return (self.x0 + self.dx / 2, self.y0 + self.dy / 2)


def solid_of(e: Entity) -> Optional[Solid]:
    a = e.attributes
    dims = parse_dims(a.get("dims_cm"))
    if dims is None or a.get("shape") not in SHAPES or len(e.location) != 3:
        return None
    dx, dy, dz = extents(a["shape"], dims, a.get("axis") if a.get("axis") in AXES else "x")
    x, y, z = (float(v) for v in e.location)
    return Solid(e.kind, a["shape"], x, y, z, dx, dy, dz)


def _ov(a0, a1, b0, b1) -> float:
    return min(a1, b1) - max(a0, b0)


def collide(a: Solid, b: Solid) -> bool:
    return _ov(a.x0, a.x1, b.x0, b.x1) > EPS and _ov(a.y0, a.y1, b.y0, b.y1) > EPS and _ov(a.z0, a.z1, b.z0, b.z1) > EPS


def _below(top: Solid, under: Solid) -> Optional[Tuple[float, float, float, float]]:
    """The footprint rectangle where ``under`` directly holds up ``top``, or None."""
    if abs(under.z1 - top.z0) > EPS:
        return None
    ox0, ox1 = max(top.x0, under.x0), min(top.x1, under.x1)
    oy0, oy1 = max(top.y0, under.y0), min(top.y1, under.y1)
    return (ox0, oy0, ox1, oy1) if ox1 - ox0 > EPS and oy1 - oy0 > EPS else None


def _touch(a: Solid, b: Solid) -> bool:
    """Faces touch (any side) over a real area, without overlapping."""
    for (a0, a1, b0, b1), others in (
        ((a.x0, a.x1, b.x0, b.x1), ((a.y0, a.y1, b.y0, b.y1), (a.z0, a.z1, b.z0, b.z1))),
        ((a.y0, a.y1, b.y0, b.y1), ((a.x0, a.x1, b.x0, b.x1), (a.z0, a.z1, b.z0, b.z1))),
        ((a.z0, a.z1, b.z0, b.z1), ((a.x0, a.x1, b.x0, b.x1), (a.y0, a.y1, b.y0, b.y1))),
    ):
        if (abs(a1 - b0) <= EPS or abs(b1 - a0) <= EPS) and all(_ov(*o) > EPS for o in others):
            return True
    return False


def _name(e: Entity) -> str:
    return f"{e.kind.replace('_', ' ')} at ({e.location[0]:g}, {e.location[1]:g}, {e.location[2]:g}) cm"


def need_of(build: BuildSpec, through_step: Optional[int] = None) -> List[InventoryItem]:
    count: Counter = Counter()
    for s in build.steps:
        if through_step is None or s.index <= through_step:
            for e in s.adds:
                count[e.kind] += 1
    return [InventoryItem(k, {}, n, 1.0) for k, n in sorted(count.items())]


def check_solids(build: BuildSpec, inventory: Optional[Sequence[InventoryItem]] = None) -> DesignReport:
    rep = DesignReport()
    placed: List[Tuple[int, Entity, Solid]] = []
    for s in build.steps:
        for e in s.adds:
            rep.parts += 1
            sd = solid_of(e)
            if sd is None:
                rep.unchecked += 1
            else:
                placed.append((s.index, e, sd))

    if inventory is not None:
        have: Counter = Counter()
        for i in inventory:
            have[i.kind] += i.count
        for kind, n in sorted(Counter(e.kind for st in build.steps for e in st.adds).items()):
            if n > have[kind]:
                rep.issues.append(Issue("error", "not_enough_parts",
                                        f"needs {n} x {kind.replace('_', ' ')} but only {have[kind]} available"))

    for i in range(len(placed)):
        if placed[i][2].z0 < -EPS:
            rep.issues.append(Issue("error", "below_table", f"{_name(placed[i][1])} is below the table", placed[i][0]))
        for j in range(i + 1, len(placed)):
            if collide(placed[i][2], placed[j][2]):
                rep.issues.append(Issue("error", "overlap", f"{_name(placed[i][1])} overlaps {_name(placed[j][1])}",
                                        max(placed[i][0], placed[j][0])))

    def grounded(upto: int) -> set:
        boxes = [(k, p[2]) for k, p in enumerate(placed) if p[0] <= upto]
        seen = {k for k, b in boxes if b.z0 <= EPS}
        frontier = list(seen)
        while frontier:
            cur = frontier.pop()
            for k, b in boxes:
                if k not in seen and _touch(placed[cur][2], b):
                    seen.add(k)
                    frontier.append(k)
        return seen

    last = len(build.steps)
    final = grounded(last)
    for k, (step, e, sd) in enumerate(placed):
        if k not in final:
            rep.issues.append(Issue("error", "floating", f"{_name(e)} is not connected to the table through anything touching it", step))
            continue
        if sd.z0 <= EPS:
            if sd.dz / max(0.1, min(sd.dx, sd.dy)) > 6:
                rep.issues.append(Issue("warning", "may_tip", f"{_name(e)} is tall and thin and may tip over", step))
            if sd.shape == "sphere" or (sd.shape == "cylinder" and sd.dz < max(sd.dx, sd.dy)):
                rep.issues.append(Issue("warning", "may_roll", f"{_name(e)} is round and may roll away", step))
            continue
        supports = [r for _, (_, _, other) in enumerate(placed) if other is not sd
                    for r in [_below(sd, other)] if r]
        if not supports:
            rep.issues.append(Issue("error", "unsupported", f"{_name(e)} has nothing underneath it, only beside it", step))
            continue
        cx, cy = sd.center
        x0, y0 = min(r[0] for r in supports), min(r[1] for r in supports)
        x1, y1 = max(r[2] for r in supports), max(r[3] for r in supports)
        if not (x0 - EPS <= cx <= x1 + EPS and y0 - EPS <= cy <= y1 + EPS):
            rep.issues.append(Issue("error", "unstable",
                                    f"{_name(e)} would topple: its centre is not over what holds it up", step))
        elif sd.shape == "sphere" or (sd.shape == "cylinder" and sd.dz < max(sd.dx, sd.dy)):
            rep.issues.append(Issue("warning", "may_roll", f"{_name(e)} is round and may roll off", step))

    for s in build.steps:
        ok_now = grounded(s.index)
        for k, (step, e, _) in enumerate(placed):
            if step == s.index and k in final and k not in ok_now:
                rep.issues.append(Issue("warning", "unsupported_at_step",
                                        f"{_name(e)} has nothing to rest on yet at step {s.index}", s.index))
    return rep


# ---- plumbing for the adapter -------------------------------------------------------------------

def entity_from_design(p: Dict[str, Any]) -> Entity:
    axis = str(p.get("axis", "x")).lower()
    return Entity(kind=normalize_name(p["kind"]),
                  location=(float(p["x"]), float(p["y"]), float(p["z"])),
                  attributes={"axis": axis if axis in AXES else "x"}, orientation=None)


def finish(build: BuildSpec, inventory: Sequence[InventoryItem]) -> None:
    """Copy each part's shape and size from the parts list (the one source of truth)."""
    sizes = {}
    for i in inventory:
        dims = parse_dims(i.attributes.get("dims_cm"))
        if dims and i.attributes.get("shape") in SHAPES:
            sizes.setdefault(i.kind, (i.attributes["shape"], i.attributes["dims_cm"], i.attributes.get("color")))
    for s in build.steps:
        for e in s.adds:
            if e.kind not in sizes:
                raise ValueError(f"no size is known for {e.kind}")
            shape, dims, color = sizes[e.kind]
            e.attributes["shape"], e.attributes["dims_cm"] = shape, dims
            if color:
                e.attributes["color"] = color


def usable(item: InventoryItem) -> bool:
    return parse_dims(item.attributes.get("dims_cm")) is not None and item.attributes.get("shape") in SHAPES


def parts_text(item: InventoryItem) -> str:
    dims = parse_dims(item.attributes["dims_cm"])
    shape = item.attributes["shape"]
    ex = {a: extents(shape, dims, a) for a in AXES}
    fmt = lambda t: " x ".join(f"{v:g}" for v in t)
    return (f"- {item.count} x {item.kind} ({shape}); size along (x, y, z) in cm: axis x -> {fmt(ex['x'])}; "
            f"axis y -> {fmt(ex['y'])}; axis z -> {fmt(ex['z'])}")


def estimate_prompt(kinds: Sequence[str]) -> str:
    return ("For each everyday object below, give its typical real-world size resting in its natural position, "
            "in centimetres, and the simplest shape that fits it (box, cylinder or sphere). "
            "length_cm is the longest side, width_cm and height_cm the other two (for a cylinder, "
            "width_cm = height_cm = diameter; for a sphere all three are the diameter).\n"
            "Objects: " + ", ".join(kinds) + "\n"
            'Reply with JSON only: {"parts": [{"kind": "...", "shape": "box", "length_cm": 0, "width_cm": 0, "height_cm": 0}]}')


def parse_estimates(text: str) -> Dict[str, Tuple[str, str]]:
    import json
    from .perception import _strip_fences
    try:
        data = json.loads(_strip_fences(text))
    except json.JSONDecodeError as exc:
        raise ValueError(f"the model did not return valid JSON ({exc.msg})") from None
    rows = data.get("parts", []) if isinstance(data, dict) else data
    out: Dict[str, Tuple[str, str]] = {}
    for r in rows if isinstance(rows, list) else []:
        try:
            dims = (float(r["length_cm"]), float(r["width_cm"]), float(r["height_cm"]))
        except (KeyError, TypeError, ValueError):
            continue
        text_dims = f"{dims[0]:g}x{dims[1]:g}x{dims[2]:g}"
        if parse_dims(text_dims) and r.get("shape") in SHAPES:
            out[normalize_name(r.get("kind", ""))] = (r["shape"], text_dims)
    return out


def estimate_sizes(items: Sequence[InventoryItem], recognizer) -> Tuple[List[InventoryItem], List[str]]:
    """Fill in missing shape/size from typical sizes. Items that already have a size are left alone."""
    need = [i for i in items if not usable(i)]
    notes: List[str] = []
    got: Dict[str, Tuple[str, str]] = {}
    if need:
        got = parse_estimates(recognizer.complete(estimate_prompt(sorted({i.kind for i in need})), temperature=0.1))
    out = []
    for i in items:
        if usable(i):
            out.append(i)
        elif i.kind in got:
            out.append(InventoryItem(i.kind, {**i.attributes, "shape": got[i.kind][0], "dims_cm": got[i.kind][1]},
                                     i.count, i.confidence))
        else:
            out.append(i)
            notes.append(f"Could not work out a size for {i.kind.replace('_', ' ')}; set one yourself.")
    return out, notes
