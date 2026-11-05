"""Core, domain-neutral data contracts for the JARVIS vision module (schema 0.2).

These dataclasses mirror the JSON schemas in ``schemas/``. They are the interface
between perception (detectors), verification, and the guidance agents owned by
other teammates. Standard library only.

An *entity* is anything that can be present or absent in a task's world: a LEGO
brick, a resistor on a breadboard, a chopped onion. It has a ``kind``, free-form
``attributes`` (color, value, state...), a ``location`` (a tuple whose meaning the
task's *domain* defines) and an optional ``orientation`` in degrees.

LEGO is the first domain: kind = "brick_2x4", attributes = {"color": "red"},
location = (x, y, layer) in studs, orientation = rotation. See domains.py.
Files written for schema 0.1 (piece_type/color/x/y/layer/rotation, "pieces")
are still accepted and read as LEGO.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_VERSION = "0.2.0"
DEFAULT_DOMAIN = "lego"  # schema 0.1 files had no domain field and were LEGO-only


class Status(str, Enum):
    CORRECT = "correct"          # current step fully and correctly done
    IN_PROGRESS = "in_progress"  # no mistakes, but items for this step still to place
    INCORRECT = "incorrect"      # at least one mistake detected
    UNCERTAIN = "uncertain"      # cannot tell (hand in frame, low confidence)


class ErrorType(str, Enum):
    MISSING_ITEM = "missing_item"            # an item from an earlier step is gone
    EXTRA_ITEM = "extra_item"                # an item the spec does not expect here
    WRONG_ATTRIBUTE = "wrong_attribute"      # right item and place, attribute differs (see detail)
    WRONG_KIND = "wrong_kind"                # right place, different kind of item
    WRONG_LOCATION = "wrong_location"
    WRONG_ORIENTATION = "wrong_orientation"


@dataclass(frozen=True)
class Entity:
    """Treat ``attributes`` as read-only; entities are compared by value, not hashed."""

    kind: str
    location: Tuple[float, ...]
    attributes: Dict[str, Any] = field(default_factory=dict)
    orientation: Optional[float] = None   # degrees; None = not applicable / unconstrained
    confidence: float = 1.0               # detector confidence; 1.0 for spec entities

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "attributes": dict(self.attributes),
            "location": list(self.location),
            "orientation": self.orientation,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Entity":
        if "kind" in d:  # schema 0.2
            location = tuple(d["location"])
            if not location:
                raise ValueError("location must not be empty")
            orientation = d.get("orientation")
            return cls(
                kind=str(d["kind"]),
                location=location,
                attributes=dict(d.get("attributes") or {}),
                orientation=None if orientation is None else orientation,
                confidence=float(d.get("confidence", 1.0)),
            )
        # schema 0.1 (LEGO piece shorthand)
        return cls(
            kind=d["piece_type"],
            location=(int(d["x"]), int(d["y"]), int(d.get("layer", 0))),
            attributes={"color": d["color"]},
            orientation=int(d.get("rotation", 0)) % 360,
            confidence=float(d.get("confidence", 1.0)),
        )

    def key(self) -> Tuple[Any, ...]:
        """Stable identity used for debouncing and de-duplication."""
        attrs = tuple(sorted((k, str(v)) for k, v in self.attributes.items()))
        return (self.kind, attrs, tuple(self.location), self.orientation)


@dataclass
class SceneState:
    """What the camera currently sees, as structured data (perception output)."""

    timestamp: float
    entities: List[Entity] = field(default_factory=list)
    hand_present: bool = False
    frame_id: Optional[str] = None
    domain: str = DEFAULT_DOMAIN

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "domain": self.domain,
            "timestamp": self.timestamp,
            "frame_id": self.frame_id,
            "hand_present": self.hand_present,
            "entities": [e.to_dict() for e in self.entities],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SceneState":
        items = d["entities"] if "entities" in d else d.get("pieces", [])
        return cls(
            timestamp=float(d.get("timestamp", 0.0)),
            entities=[Entity.from_dict(e) for e in items],
            hand_present=bool(d.get("hand_present", False)),
            frame_id=d.get("frame_id"),
            domain=d.get("domain", DEFAULT_DOMAIN),
        )


@dataclass
class StepSpec:
    index: int                 # 1-based
    instruction: str
    adds: List[Entity]         # entities that appear in this step

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "instruction": self.instruction,
            "adds": [e.to_dict() for e in self.adds],
        }


@dataclass
class BuildSpec:
    """Ground truth for a task: ordered steps, each adding entities."""

    build_id: str
    name: str
    steps: List[StepSpec]
    domain: str = DEFAULT_DOMAIN

    def expected_through(self, step: int) -> List[Entity]:
        """All entities that should exist once ``step`` is complete."""
        return [e for s in self.steps if s.index <= step for e in s.adds]

    def adds_in(self, step: int) -> List[Entity]:
        return [e for s in self.steps if s.index == step for e in s.adds]

    def adds_after(self, step: int) -> List[Tuple[int, Entity]]:
        return [(s.index, e) for s in self.steps if s.index > step for e in s.adds]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BuildSpec":
        steps = [
            StepSpec(
                index=int(s["index"]),
                instruction=s.get("instruction", ""),
                adds=[Entity.from_dict(e) for e in s["adds"]],
            )
            for s in d["steps"]
        ]
        return cls(
            build_id=d["build_id"],
            name=d.get("name", d["build_id"]),
            steps=steps,
            domain=d.get("domain", DEFAULT_DOMAIN),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "domain": self.domain,
            "build_id": self.build_id,
            "name": self.name,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass
class EntityError:
    error_type: ErrorType
    expected: Optional[Entity]
    observed: Optional[Entity]
    confidence: float
    # machine-readable hint: attribute names for wrong_attribute ("color"),
    # "belongs_to_step_3" for an extra item that is from a later step
    detail: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_type": self.error_type.value,
            "expected": self.expected.to_dict() if self.expected else None,
            "observed": self.observed.to_dict() if self.observed else None,
            "confidence": self.confidence,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EntityError":
        expected, observed = d.get("expected"), d.get("observed")
        return cls(
            error_type=ErrorType(d["error_type"]),
            expected=Entity.from_dict(expected) if expected else None,
            observed=Entity.from_dict(observed) if observed else None,
            confidence=float(d.get("confidence", 1.0)),
            detail=d.get("detail"),
        )

    def signature(self) -> Tuple[Any, ...]:
        return (
            self.error_type.value,
            self.expected.key() if self.expected else None,
            self.observed.key() if self.observed else None,
        )


@dataclass
class VerificationResult:
    """Output of verifying a scene against a build step (for the guidance agent)."""

    build_id: str
    step: int
    status: Status
    confidence: float
    timestamp: float
    errors: List[EntityError] = field(default_factory=list)
    pending: List[Entity] = field(default_factory=list)  # still to place this step
    reason: Optional[str] = None  # why uncertain, e.g. "hand_in_frame"
    domain: str = DEFAULT_DOMAIN

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "domain": self.domain,
            "build_id": self.build_id,
            "step": self.step,
            "status": self.status.value,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "reason": self.reason,
            "errors": [e.to_dict() for e in self.errors],
            "pending": [e.to_dict() for e in self.pending],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VerificationResult":
        return cls(
            build_id=d["build_id"],
            step=int(d["step"]),
            status=Status(d["status"]),
            confidence=float(d.get("confidence", 1.0)),
            timestamp=float(d.get("timestamp", 0.0)),
            errors=[EntityError.from_dict(e) for e in d.get("errors", [])],
            pending=[Entity.from_dict(e) for e in d.get("pending", [])],
            reason=d.get("reason"),
            domain=d.get("domain", DEFAULT_DOMAIN),
        )

    def signature(self) -> Tuple[Any, ...]:
        """Stable identity of this result for debouncing (ignores timestamps)."""
        return (
            self.status.value,
            tuple(sorted(str(e.signature()) for e in self.errors)),
        )
