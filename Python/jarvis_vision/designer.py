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

from .adapters import LEGO, Adapter, LEGO_FORMAT as FORMAT, LEGO_RULES as RULES
from .designcheck import DesignReport
from .models import BuildSpec, StepSpec
from .perception import InventoryItem, _strip_fences

def usable(inventory: Sequence[InventoryItem], adapter: Adapter = LEGO) -> List[InventoryItem]:
    """Only parts the domain can reason about."""
    return adapter.usable_items(inventory)


def _parts_text(inventory, adapter):
    if adapter.parts_text:
        return "\n".join(adapter.parts_text(i) for i in usable(inventory, adapter))
    return "\n".join(f"- {i.count} x {i.kind}, " + (f"color {i.attributes['color']}" if i.attributes.get("color")
                      else ", ".join(f"{k} {v}" for k, v in i.attributes.items()) or "any")
                      for i in usable(inventory, adapter))


def design_prompt(inventory: Sequence[InventoryItem], n: int, adapter: Adapter = LEGO) -> str:
    return (f"You design small {adapter.title} that can be made from a given set of parts.\n\n{adapter.rules}\n\n"
            f"Parts available:\n{_parts_text(inventory, adapter)}\n\nPropose {n} different designs.\n\n{adapter.fmt}")


def repair_prompt(inventory: Sequence[InventoryItem], failed: List[Tuple[Dict[str, Any], List[str]]],
                  adapter: Adapter = LEGO) -> str:
    blocks = "\n\n".join(f"Design:\n{json.dumps(d)}\nProblems:\n" + "\n".join(f"- {m}" for m in msgs)
                         for d, msgs in failed)
    return (f"These {adapter.title} have problems. Fix each one so it follows every rule, changing as little as "
            f"possible, and return them in the same format.\n\n{adapter.rules}\n\n"
            f"Parts available:\n{_parts_text(inventory, adapter)}\n\n{blocks}\n\n{adapter.fmt}")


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


def to_build(design: Dict[str, Any], build_id: str, adapter: Adapter = LEGO) -> BuildSpec:
    steps: List[StepSpec] = []
    for i, raw in enumerate(design.get("steps") or [], start=1):
        adds = [adapter.entity_from_design(p) for p in raw.get(adapter.parts_key) or []]
        if raw.get("tip") and raw.get("instruction"):
            raw = {**raw, "instruction": f"{str(raw['instruction']).rstrip()} Tip: {raw['tip']}"}
        if adds or adapter.domain == "anything":
            steps.append(StepSpec(index=len(steps) + 1, instruction=str(raw.get("instruction") or f"Step {i}"), adds=adds))
    if not steps:
        raise ValueError("the design has no steps")
    return BuildSpec(build_id=build_id, name=str(design.get("name") or build_id),
                     steps=steps, domain=adapter.domain)


@dataclass
class DesignResult:
    options: List[Dict[str, Any]] = field(default_factory=list)
    rejected: int = 0
    notes: List[str] = field(default_factory=list)


def _evaluate(designs, inventory, prefix, start, adapter=LEGO) -> Tuple[List[Tuple[BuildSpec, Dict[str, Any], DesignReport]],
                                                           List[Tuple[Dict[str, Any], List[str]]]]:
    good, bad = [], []
    for k, d in enumerate(designs, start=start):
        try:
            build = to_build(d, f"{prefix}{k}", adapter)
            if adapter.finish:
                adapter.finish(build, inventory)
            rep = adapter.check(build, inventory)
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
                    repair_rounds: int = 1, adapter: Adapter = LEGO) -> DesignResult:
    result = DesignResult()
    if not usable(inventory, adapter):
        result.notes.append(f"No parts this kind of task can use were recognized ({adapter.title}), so there is nothing to design with.")
        return result
    drafts = parse_designs(recognizer.complete(design_prompt(inventory, n, adapter)))
    good, bad = _evaluate(drafts, inventory, "gen", 1, adapter)
    for _ in range(repair_rounds):
        if not bad or len(good) >= n:
            break
        fixed = parse_designs(recognizer.complete(repair_prompt(inventory, bad, adapter), temperature=0.4))
        g2, bad = _evaluate(fixed, inventory, "gen", len(drafts) + 1 + len(good), adapter)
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
