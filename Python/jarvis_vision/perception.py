"""What a vision model says it sees, as plain data, plus the clean-up around it.

A model looks at a photo (or several frames of a video) and lists the objects it
finds. Everything here is model-independent: parsing the reply defensively,
merging frames of a video, and turning raw sightings into an inventory
(kind + attributes + count). The actual model call lives in gemini.py.
"""
from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]  # ymin, xmin, ymax, xmax, each 0..1


@dataclass(frozen=True)
class Observation:
    kind: str
    attributes: Dict[str, Any]
    confidence: float
    box: Optional[Box] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "attributes": dict(self.attributes),
                "confidence": self.confidence, "box": list(self.box) if self.box else None}


@dataclass
class Recognition:
    """One frame's worth of sightings."""
    observations: List[Observation] = field(default_factory=list)
    hand_present: bool = False
    notes: List[str] = field(default_factory=list)  # things we had to skip or fix


@dataclass(frozen=True)
class InventoryItem:
    kind: str
    attributes: Dict[str, Any]
    count: int
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "attributes": dict(self.attributes),
                "count": self.count, "confidence": self.confidence}


def normalize_name(text: Any) -> str:
    """'Brick 2x4' / 'brick-2x4' -> 'brick_2x4'."""
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def _key(kind: str, attrs: Dict[str, Any]) -> Tuple[str, Tuple[Tuple[str, str], ...]]:
    return kind, tuple(sorted((k, str(v)) for k, v in attrs.items()))


_DIMS_IN_NAME = re.compile(r"^(.*?)_?(\d+)x(\d+)$")
_DIMS_VALUE = re.compile(r"^(\d+)x(\d+)$")


def canonical_kind(kind: str, attrs: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Put stud dimensions in the kind, smaller number first: ('plate', {'size': '8x1'})
    -> ('plate_1x8', {}); 'brick_4x2' -> 'brick_2x4'. Models are inconsistent about
    where they put the size, and matching against a build needs one form."""
    attrs = dict(attrs)
    m = _DIMS_IN_NAME.match(kind)
    if m:
        a, b = sorted((int(m.group(2)), int(m.group(3))))
        return (f"{m.group(1)}_{a}x{b}" if m.group(1) else f"{a}x{b}"), attrs
    for k, v in list(attrs.items()):
        d = _DIMS_VALUE.match(str(v))
        if d:
            a, b = sorted((int(d.group(1)), int(d.group(2))))
            del attrs[k]
            return f"{kind}_{a}x{b}", attrs
    return kind, attrs


def _strip_fences(text: str) -> str:
    text = text.strip()
    m = re.match(r"^```[a-zA-Z]*\s*(.*?)\s*```$", text, re.S)
    return m.group(1) if m else text


def _box(raw: Any) -> Optional[Box]:
    """Models return [ymin, xmin, ymax, xmax] on a 0..1000 scale."""
    if not (isinstance(raw, (list, tuple)) and len(raw) == 4):
        return None
    try:
        y0, x0, y1, x1 = (float(v) / 1000.0 for v in raw)
    except (TypeError, ValueError):
        return None
    y0, x0, y1, x1 = (min(1.0, max(0.0, v)) for v in (y0, x0, y1, x1))
    if y1 <= y0 or x1 <= x0:
        return None
    return (y0, x0, y1, x1)


def parse_recognition(text: str) -> Recognition:
    """Turn a model's JSON reply into a Recognition. Never raises on bad items:
    they are skipped and mentioned in ``notes``. Raises ValueError if the reply
    is not JSON at all."""
    try:
        data = json.loads(_strip_fences(text))
    except json.JSONDecodeError as exc:
        raise ValueError(f"the model did not return valid JSON ({exc.msg})") from None
    if isinstance(data, list):
        data = {"items": data}
    if not isinstance(data, dict):
        raise ValueError("the model's JSON must be an object or a list")
    rec = Recognition(hand_present=bool(data.get("hand_present", False)))
    items = data.get("items", data.get("objects", []))
    if not isinstance(items, list):
        raise ValueError("'items' must be a list")
    for i, raw in enumerate(items):
        if not isinstance(raw, dict) or not raw.get("kind"):
            rec.notes.append(f"item {i}: skipped (no kind)")
            continue
        attrs = raw.get("attributes")
        attrs = {normalize_name(k): normalize_name(v) if isinstance(v, str) else v
                 for k, v in (attrs.items() if isinstance(attrs, dict) else [])}
        if "color" in raw and "color" not in attrs:
            attrs["color"] = normalize_name(raw["color"])
        try:
            conf = float(raw.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        kind, attrs = canonical_kind(normalize_name(raw["kind"]), attrs)
        rec.observations.append(Observation(
            kind=kind, attributes=attrs,
            confidence=min(1.0, max(0.0, conf)), box=_box(raw.get("box"))))
    return rec


def to_inventory(recognitions: Iterable[Recognition], min_confidence: float = 0.5
                 ) -> Tuple[List[InventoryItem], List[str]]:
    """Merge one or more frames into an inventory.

    Per kind+attributes the count is the *median* over frames (a part hidden in one
    frame does not vanish, a one-frame hallucination does not appear). Sightings
    below ``min_confidence`` are dropped and reported."""
    recs = list(recognitions)
    notes: List[str] = []
    per_frame: List[Dict[Any, List[float]]] = []
    attrs_of: Dict[Any, Dict[str, Any]] = {}
    for rec in recs:
        counts: Dict[Any, List[float]] = defaultdict(list)
        for o in rec.observations:
            k = _key(o.kind, o.attributes)
            attrs_of[k] = o.attributes
            if o.confidence < min_confidence:
                notes.append(f"ignored low-confidence {o.kind} ({o.confidence:.2f})")
                continue
            counts[k].append(o.confidence)
        per_frame.append(counts)
    items: List[InventoryItem] = []
    for k in sorted({k for f in per_frame for k in f}):
        n = int(round(statistics.median(len(f.get(k, [])) for f in per_frame)))
        if n <= 0:
            continue
        confs = [c for f in per_frame for c in f.get(k, [])]
        items.append(InventoryItem(k[0], attrs_of[k], n, round(sum(confs) / len(confs), 3)))
    return items, notes
