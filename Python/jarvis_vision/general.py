"""The open-ended domain: any pile of tools and parts, no fixed geometry.

For a pile of arbitrary things there is no rule set that can prove a project works, so this
domain checks only what code CAN check, and says plainly that the rest is not checked:

  * every part a step uses is in your photo, and not more of it than you have
    (parts that are NOT in the photo must be flagged as extras, and there may be only a few)
  * the design has real steps

Whether the project is sensible, safe and will hold together is the model's judgement, which is
why the walkthrough has a "check my work" photo step and why you can correct the parts list first.

Design format, per part in a step: {"kind": "wood_screw", "count": 4, "from_photo": true}.
An Entity's attributes carry {"count": n} and, for extras, {"extra": true}. Locations carry no meaning.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

from .designcheck import DesignReport, Issue
from .models import BuildSpec, Entity
from .perception import InventoryItem, normalize_name

MAX_EXTRAS = 3


def count_of(e: Entity) -> int:
    try:
        return max(1, int(e.attributes.get("count", 1)))
    except (TypeError, ValueError):
        return 1


def entity_from_design(p: Dict[str, Any]) -> Entity:
    attrs: Dict[str, Any] = {"count": max(1, int(p.get("count", 1)))}
    if p.get("from_photo") is False:
        attrs["extra"] = True
    for key in ("color", "size", "material"):
        if p.get(key):
            attrs[key] = normalize_name(p[key])
    return Entity(kind=normalize_name(p["kind"]), location=(0,), attributes=attrs, orientation=None)


def need_of(build: BuildSpec, through_step: Optional[int] = None) -> List[InventoryItem]:
    """Parts to gather, by kind only (colour or size from the model's design are descriptions, not identity)."""
    count: Counter = Counter()
    for s in build.steps:
        if through_step is not None and s.index > through_step:
            continue
        for e in s.adds:
            if not e.attributes.get("extra"):
                count[e.kind] += count_of(e)
    return [InventoryItem(k, {}, n, 1.0) for k, n in sorted(count.items())]


def check_project(build: BuildSpec, inventory: Optional[Sequence[InventoryItem]] = None) -> DesignReport:
    rep = DesignReport()
    used: Counter = Counter()
    extras = set()
    for s in build.steps:
        for e in s.adds:
            rep.parts += 1
            rep.unchecked += 1               # nothing here is physically verified
            if e.attributes.get("extra"):
                extras.add(e.kind)
            else:
                used[e.kind] += count_of(e)
    if not build.steps:
        rep.issues.append(Issue("error", "no_steps", "the project has no steps"))
    if len(extras) > MAX_EXTRAS:
        rep.issues.append(Issue("error", "too_many_extras",
                                f"needs {len(extras)} things that are not in your photo (limit {MAX_EXTRAS})"))
    elif extras:
        rep.issues.append(Issue("warning", "extras",
                                "also needs, not in your photo: " + ", ".join(k.replace("_", " ") for k in sorted(extras))))
    if inventory is not None:
        have: Counter = Counter()
        for i in inventory:
            have[i.kind] += i.count
        for kind, n in sorted(used.items()):
            label = kind.replace("_", " ")
            if kind not in have:
                rep.issues.append(Issue("error", "not_in_photo",
                                        f"uses {label}, which is not in your photo (mark it as an extra or drop it)"))
            elif n > have[kind]:
                rep.issues.append(Issue("error", "not_enough_parts",
                                        f"needs {n} x {label} but only {have[kind]} available"))
    return rep
