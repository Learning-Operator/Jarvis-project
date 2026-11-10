"""Propose things you can build with the parts you have.

A language model drafts a few small designs as JSON using only the parts in the
inventory. The model is NOT trusted: every draft goes through designcheck (parts
available, no overlaps, nothing floating, sensible build order). Drafts that fail
are sent back once with the exact problems so the model can fix them; whatever
still fails is dropped. What comes out is buildable on paper, not guaranteed to be
pretty, and it is geometry-checked only (it does not simulate tipping over).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .designcheck import DesignReport, check_design
from .geometry import box_of
from .models import BuildSpec, Entity, StepSpec
from .perception import InventoryItem, _strip_fences, normalize_name

RULES = """\
Coordinates:
- x and y are in studs and give the part's lowest corner. layer is the height of the part's
  underside in plate units: 0 means resting on the table, a brick is 3 plates tall, a plate or
  tile is 1 tall. So a brick on the table has layer 0 and a brick on top of it has layer 3.
- rotation 0 means the long side runs along x. rotation 90 means it runs along y.
- A 2x4 brick at x=0, y=0, rotation 0 covers x 0..4 and y 0..2.
Rules a design must follow:
- Use ONLY the parts below, and never more of a part than its count.
- Every part must be attached to the part under it (or above it): footprints must overlap
  on the stud grid. Nothing may float. Two parts must never occupy the same space.
- Nothing can sit on a tile.
- Order the steps so each step attaches to what is already built.
- Keep designs small and recognizable (6 to 20 parts), with 3 to 8 steps. Prefer designs
  that use several different parts and colors over one tower."""

FORMAT = """\
Reply with JSON only:
{"designs": [{"name": "...", "description": "one sentence",
  "steps": [{"instruction": "plain sentence", "adds": [
     {"kind": "brick_2x4", "color": "red", "x": 0, "y": 0, "layer": 0, "rotation": 0}]}]}]}"""


def usable(inventory: Sequence[InventoryItem]) -> List[InventoryItem]:
    """Only parts we can reason about geometrically."""
    return [i for i in inventory
            if box_of(Entity(kind=i.kind, location=(0, 0, 0), attributes={}, orientation=0)) is not None]


def design_prompt(inventory: Sequence[InventoryItem], n: int) -> str:
    parts = "\n".join(f"- {i.count} x {i.kind}, color {i.attributes.get('color', 'any')}" for i in usable(inventory))
    return (f"You design small LEGO builds that can be assembled from a given pile.\n\n{RULES}\n\n"
            f"Parts available:\n{parts}\n\nPropose {n} different designs.\n\n{FORMAT}")


def repair_prompt(inventory: Sequence[InventoryItem], failed: List[Tuple[Dict[str, Any], List[str]]]) -> str:
    parts = "\n".join(f"- {i.count} x {i.kind}, color {i.attributes.get('color', 'any')}" for i in usable(inventory))
    blocks = "\n\n".join(f"Design:\n{json.dumps(d)}\nProblems:\n" + "\n".join(f"- {m}" for m in msgs)
                         for d, msgs in failed)
    return (f"These LEGO designs have problems. Fix each one so it follows every rule, changing as little as "
            f"possible, and return them in the same format.\n\n{RULES}\n\nParts available:\n{parts}\n\n"
            f"{blocks}\n\n{FORMAT}")


def parse_designs(text: str) -> List[Dict[str, Any]]:
    try:
        data = json.loads(_strip_fences(text))
    except json.JSONDecodeError as exc:
        raise ValueError(f"the model did not return valid JSON ({exc.msg})") from None
    if isinstance(data, dict):
        data = data.get("designs", [])
    if not isinstance(data, list):
        raise ValueError("expected a list of designs")
    return [d for d in data if isinstance(d, dict)]


def to_build(design: Dict[str, Any], build_id: str) -> BuildSpec:
    steps: List[StepSpec] = []
    for i, raw in enumerate(design.get("steps") or [], start=1):
        adds = []
        for p in raw.get("adds") or []:
            adds.append(Entity(
                kind=normalize_name(p["kind"]),
                location=(int(p["x"]), int(p["y"]), int(p["layer"])),
                attributes={"color": normalize_name(p.get("color", ""))} if p.get("color") else {},
                orientation=int(p.get("rotation", 0)) % 360))
        if adds:
            steps.append(StepSpec(index=len(steps) + 1, instruction=str(raw.get("instruction") or f"Step {i}"), adds=adds))
    if not steps:
        raise ValueError("the design has no steps")
    return BuildSpec(build_id=build_id, name=str(design.get("name") or build_id),
                     steps=steps, domain="lego")


@dataclass
class DesignResult:
    options: List[Dict[str, Any]] = field(default_factory=list)
    rejected: int = 0
    notes: List[str] = field(default_factory=list)


def _evaluate(designs, inventory, prefix, start) -> Tuple[List[Tuple[BuildSpec, Dict[str, Any], DesignReport]],
                                                           List[Tuple[Dict[str, Any], List[str]]]]:
    good, bad = [], []
    for k, d in enumerate(designs, start=start):
        try:
            build = to_build(d, f"{prefix}{k}")
            rep = check_design(build, inventory)
        except (KeyError, TypeError, ValueError) as exc:
            bad.append((d, [f"malformed design: {exc}"]))
            continue
        errors = [i.message for i in rep.issues if i.severity == "error"]
        if errors:
            bad.append((d, errors[:6]))
        else:
            good.append((build, d, rep))
    return good, bad


def propose_designs(inventory: Sequence[InventoryItem], recognizer, n: int = 4,
                    repair_rounds: int = 1) -> DesignResult:
    result = DesignResult()
    if not usable(inventory):
        result.notes.append("No plain bricks, plates or tiles were recognized, so there is nothing to design with.")
        return result
    drafts = parse_designs(recognizer.complete(design_prompt(inventory, n)))
    good, bad = _evaluate(drafts, inventory, "gen", 1)
    for _ in range(repair_rounds):
        if not bad or len(good) >= n:
            break
        fixed = parse_designs(recognizer.complete(repair_prompt(inventory, bad), temperature=0.4))
        g2, bad = _evaluate(fixed, inventory, "gen", len(drafts) + 1 + len(good))
        good += g2
    result.rejected = max(0, len(drafts) - len(good))   # drafts that never became valid
    seen = set()
    for build, d, rep in good:
        sig = tuple(sorted((e.kind, tuple(e.location), e.orientation, str(e.attributes)) for s in build.steps for e in s.adds))
        if sig in seen:
            continue
        seen.add(sig)
        result.options.append({"id": build.build_id, "name": build.name,
                               "description": str(d.get("description") or ""),
                               "parts": rep.parts, "warnings": [i.message for i in rep.issues],
                               "build": build.to_dict()})
        if len(result.options) >= n:
            break
    if not result.options:
        result.notes.append("The model's designs did not pass the buildability checks. Try again, or with more parts.")
    return result
