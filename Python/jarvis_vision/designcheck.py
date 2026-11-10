"""Is this design actually buildable with these parts?

Checks a BuildSpec (a designed or saved build) for the things a person would hit:
  * uses more parts than you have                     (error, only if an inventory is given)
  * two parts occupy the same space                   (error)
  * a part is not attached to anything below/above    (error: floating in the final build)
  * a part has nothing to sit on at the step it is placed (warning: build order)
  * something sits on a tile (tiles have no studs)    (error)
Parts without geometry (slopes, technic, ...) are skipped and reported as unchecked.
This is geometry only: it does not simulate whether a tall or lopsided build will tip over.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .geometry import Box, box_of
from .inventory import compare, need_from_build
from .models import BuildSpec, Entity
from .perception import InventoryItem


@dataclass
class Issue:
    severity: str        # "error" | "warning"
    code: str
    message: str
    step: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"severity": self.severity, "code": self.code, "message": self.message, "step": self.step}


@dataclass
class DesignReport:
    issues: List[Issue] = field(default_factory=list)
    parts: int = 0
    unchecked: int = 0

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "parts": self.parts, "unchecked": self.unchecked,
                "issues": [i.to_dict() for i in self.issues]}


def _name(e: Entity) -> str:
    c = e.attributes.get("color")
    return f"{c + ' ' if c else ''}{e.kind} at {tuple(e.location)}"


def _touch(a: Box, b: Box) -> bool:
    """Stud-connected: one sits directly on the other with shared footprint."""
    return a.footprint_overlap(b) > 0 and (a.z1 == b.z0 or b.z1 == a.z0)


def check_design(build: BuildSpec, inventory: Optional[Sequence[InventoryItem]] = None) -> DesignReport:
    rep = DesignReport()
    placed: List[Tuple[int, Entity, Box]] = []
    for s in build.steps:
        for e in s.adds:
            rep.parts += 1
            b = box_of(e)
            if b is None:
                rep.unchecked += 1
            else:
                placed.append((s.index, e, b))

    if inventory is not None:
        for line in compare(need_from_build(build), inventory).missing:
            label = f"{line.attributes.get('color', '')} {line.kind}".strip()
            rep.issues.append(Issue("error", "not_enough_parts",
                                    f"needs {line.need} x {label} but only {line.have} available"))

    for i in range(len(placed)):
        for j in range(i + 1, len(placed)):
            if placed[i][2].collides(placed[j][2]):
                rep.issues.append(Issue("error", "overlap",
                                        f"{_name(placed[i][1])} overlaps {_name(placed[j][1])}",
                                        max(placed[i][0], placed[j][0])))

    for _, e, b in placed:
        if b.family == "tile":
            for _, e2, b2 in placed:
                if b2.z0 == b.z1 and b.footprint_overlap(b2) > 0:
                    rep.issues.append(Issue("error", "on_tile", f"{_name(e2)} sits on a tile, which has no studs"))

    def grounded(upto: int) -> set:
        boxes = [(k, p[2]) for k, p in enumerate(placed) if p[0] <= upto]
        seen = {k for k, b in boxes if b.z0 == 0}
        frontier = list(seen)
        while frontier:
            cur = frontier.pop()
            for k, b in boxes:
                if k not in seen and _touch(placed[cur][2], b):
                    seen.add(k)
                    frontier.append(k)
        return seen

    final = grounded(len(build.steps))
    for k, (step, e, _) in enumerate(placed):
        if k not in final:
            rep.issues.append(Issue("error", "floating", f"{_name(e)} is not attached to anything that reaches the baseplate", step))
    for s in build.steps:
        ok_now = grounded(s.index)
        for k, (step, e, _) in enumerate(placed):
            if step == s.index and k in final and k not in ok_now:
                rep.issues.append(Issue("warning", "unsupported_at_step",
                                        f"{_name(e)} has nothing to attach to yet at step {s.index}", s.index))
    return rep
