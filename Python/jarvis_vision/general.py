"""Check the structured parts of an open-ended project against the reviewed inventory.

Locations carry no meaning. The project walkthrough still supports older builds
whose entities carry the extra flag.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

from .designcheck import DesignReport, Issue
from .models import BuildSpec, Entity
from .perception import InventoryItem, normalize_name

IDENTITY = ("color", "size", "material")


def count_of(e: Entity) -> int:
    try:
        return max(1, int(e.attributes.get("count", 1)))
    except (TypeError, ValueError):
        return 1


def entity_from_design(p: Dict[str, Any]) -> Entity:
    count = p.get("count", 1)
    if type(count) is not int or count < 1:
        raise ValueError("project part counts must be positive integers")
    attrs: Dict[str, Any] = {"count": count}
    if p.get("from_photo") is False:
        attrs["extra"] = True
    for key in IDENTITY:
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


def _part_key(kind, attributes):
    return kind, tuple((key, normalize_name(attributes[key])) for key in IDENTITY if attributes.get(key))


def check_project(build: BuildSpec, inventory: Optional[Sequence[InventoryItem]] = None) -> DesignReport:
    rep = DesignReport()
    used: Counter = Counter()
    for s in build.steps:
        for e in s.adds:
            count = count_of(e)
            rep.parts += count
            rep.unchecked += count
            if e.attributes.get("extra"):
                rep.issues.append(Issue("error", "unlisted_extra",
                                        f"remove {e.kind}: projects cannot require extra supplies", s.index))
            else:
                used[_part_key(e.kind, e.attributes)] += count
    if not build.steps:
        rep.issues.append(Issue("error", "no_steps", "the project has no steps"))
    elif not rep.parts:
        rep.issues.append(Issue("error", "no_parts", "the project must use parts from the inventory"))
    if inventory is not None:
        have: Counter = Counter()
        kinds = {i.kind for i in inventory}
        for i in inventory:
            have[_part_key(i.kind, i.attributes)] += i.count
        for (kind, attributes), n in sorted(used.items()):
            label = kind.replace("_", " ")
            if kind not in kinds:
                rep.issues.append(Issue("error", "not_in_photo",
                                        f"uses {label}, which is missing from the reviewed inventory"))
                continue
            if attributes:
                label += " (" + ", ".join(f"{key}={value}" for key, value in attributes) + ")"
            available = have[kind, attributes]
            if n > available:
                rep.issues.append(Issue("error", "not_enough_parts",
                                        f"needs {n} x {label} but only {available} available with those attributes"))
    return rep
