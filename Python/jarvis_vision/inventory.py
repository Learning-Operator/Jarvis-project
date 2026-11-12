"""Need versus have: what a task requires against what is on the table.

``need`` comes from a BuildSpec (or any list of Entities); ``have`` from an
inventory (see perception.py). The comparison is plain counting, no model.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import BuildSpec, Entity
from .perception import InventoryItem, _key


@dataclass
class Line:
    kind: str
    attributes: Dict[str, Any]
    need: int
    have: int

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "attributes": dict(self.attributes), "need": self.need,
                "have": self.have}


@dataclass
class InventoryReport:
    ok: List[Line] = field(default_factory=list)          # have enough
    missing: List[Line] = field(default_factory=list)     # have < need
    extra: List[Line] = field(default_factory=list)       # have, not needed
    substitutes: List[str] = field(default_factory=list)  # same kind, different attribute

    @property
    def complete(self) -> bool:
        return not self.missing

    def to_dict(self) -> Dict[str, Any]:
        return {"complete": self.complete, "ok": [l.to_dict() for l in self.ok],
                "missing": [l.to_dict() for l in self.missing],
                "extra": [l.to_dict() for l in self.extra], "substitutes": self.substitutes}


def need_from_entities(entities: Sequence[Entity]) -> List[InventoryItem]:
    counts: Counter = Counter(_key(e.kind, e.attributes) for e in entities)
    attrs = {_key(e.kind, e.attributes): e.attributes for e in entities}
    return [InventoryItem(k[0], attrs[k], n, 1.0) for k, n in sorted(counts.items())]


def need_from_build(build: BuildSpec, through_step: Optional[int] = None) -> List[InventoryItem]:
    last = through_step if through_step is not None else len(build.steps)
    return need_from_entities(build.expected_through(last))


def _label(kind: str, attrs: Dict[str, Any]) -> str:
    a = ", ".join(f"{k}={v}" for k, v in sorted(attrs.items()))
    return f"{kind} ({a})" if a else kind


def compare(need: Sequence[InventoryItem], have: Sequence[InventoryItem]) -> InventoryReport:
    have_left: Counter = Counter()
    for h in have:
        have_left[_key(h.kind, h.attributes)] += h.count
    attrs_of = {_key(h.kind, h.attributes): h.attributes for h in have}
    rep = InventoryReport()
    short: List[Tuple[Any, InventoryItem, int]] = []
    for n in need:
        k = _key(n.kind, n.attributes)
        got = have_left.get(k, 0)
        use = min(got, n.count)
        have_left[k] = got - use
        line = Line(n.kind, n.attributes, n.count, got)
        if got >= n.count:
            rep.ok.append(line)
        else:
            rep.missing.append(line)
            short.append((k, n, n.count - got))
    for k, left in sorted(have_left.items()):
        if left > 0:
            rep.extra.append(Line(k[0], attrs_of[k], 0, left))
    # A missing item may be sitting in the pile as the wrong variant (e.g. wrong colour).
    for _, n, lack in short:
        for e in rep.extra:
            if e.kind == n.kind and e.have > 0:
                rep.substitutes.append(
                    f"need {_label(n.kind, n.attributes)} but you have {e.have} x "
                    f"{_label(e.kind, e.attributes)}: not the same")
                break
    return rep
