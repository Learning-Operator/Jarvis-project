"""Core data contracts for the JARVIS vision module.

These dataclasses mirror the JSON schemas in ``schemas/``. They are the
interface between perception (detectors), verification, and the guidance
agents owned by other teammates. Standard library only.

Coordinate convention (see docs/vision/DESIGN.md):
  * ``x`` / ``y`` are stud coordinates of a piece's anchor stud (its minimum
    corner when rotation is 0) on the baseplate grid, origin at one corner.
  * ``layer`` is the vertical level, 0 = directly on the baseplate.
  * ``rotation`` is degrees clockwise viewed from above, a multiple of 90.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_VERSION = "0.1.0"


class Status(str, Enum):
    CORRECT = "correct"          # current step fully and correctly done
    IN_PROGRESS = "in_progress"  # no mistakes, but pieces for this step still to place
    INCORRECT = "incorrect"      # at least one mistake detected
    UNCERTAIN = "uncertain"      # cannot tell (hand in frame, low confidence)


class ErrorType(str, Enum):
    MISSING_PIECE = "missing_piece"          # a piece from an earlier step is gone
    EXTRA_PIECE = "extra_piece"              # a piece that the spec does not expect here
    WRONG_COLOR = "wrong_color"
    WRONG_PIECE = "wrong_piece"              # right place, different piece type
    WRONG_POSITION = "wrong_position"
    WRONG_ORIENTATION = "wrong_orientation"


@dataclass(frozen=True)
class Piece:
    piece_type: str            # e.g. "brick_2x4"
    color: str                 # e.g. "red"
    x: int
    y: int
    layer: int = 0
    rotation: int = 0          # 0, 90, 180, 270
    confidence: float = 1.0    # detector confidence; 1.0 for spec pieces

    @property
    def position(self) -> Tuple[int, int, int]:
        return (self.x, self.y, self.layer)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "piece_type": self.piece_type,
            "color": self.color,
            "x": self.x,
            "y": self.y,
            "layer": self.layer,
            "rotation": self.rotation,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Piece":
        return cls(
            piece_type=d["piece_type"],
            color=d["color"],
            x=int(d["x"]),
            y=int(d["y"]),
            layer=int(d.get("layer", 0)),
            rotation=int(d.get("rotation", 0)) % 360,
            confidence=float(d.get("confidence", 1.0)),
        )


_DIMS = re.compile(r"(\d+)x(\d+)$")


def rotation_equivalent(piece_type: str, r1: int, r2: int) -> bool:
    """True if two rotations look identical for this piece type.

    Square pieces (2x2) are symmetric under any 90 degree turn; rectangular
    pieces (2x4) under 180. Unparseable types require an exact match.
    """
    r1, r2 = r1 % 360, r2 % 360
    m = _DIMS.search(piece_type)
    if not m:
        return r1 == r2
    w, h = int(m.group(1)), int(m.group(2))
    if w == h:
        return True
    return (r1 - r2) % 180 == 0


@dataclass
class SceneState:
    """What the camera currently sees, as structured data (perception output)."""

    timestamp: float
    pieces: List[Piece] = field(default_factory=list)
    hand_present: bool = False
    frame_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "timestamp": self.timestamp,
            "frame_id": self.frame_id,
            "hand_present": self.hand_present,
            "pieces": [p.to_dict() for p in self.pieces],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SceneState":
        return cls(
            timestamp=float(d.get("timestamp", 0.0)),
            pieces=[Piece.from_dict(p) for p in d.get("pieces", [])],
            hand_present=bool(d.get("hand_present", False)),
            frame_id=d.get("frame_id"),
        )


@dataclass
class StepSpec:
    index: int                 # 1-based
    instruction: str
    adds: List[Piece]          # pieces placed in this step

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "instruction": self.instruction,
            "adds": [p.to_dict() for p in self.adds],
        }


@dataclass
class BuildSpec:
    """Ground truth for a build: ordered steps, each adding pieces."""

    build_id: str
    name: str
    steps: List[StepSpec]

    def expected_through(self, step: int) -> List[Piece]:
        """All pieces that should exist once ``step`` is complete."""
        return [p for s in self.steps if s.index <= step for p in s.adds]

    def adds_in(self, step: int) -> List[Piece]:
        return [p for s in self.steps if s.index == step for p in s.adds]

    def adds_after(self, step: int) -> List[Tuple[int, Piece]]:
        return [(s.index, p) for s in self.steps if s.index > step for p in s.adds]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BuildSpec":
        steps = [
            StepSpec(
                index=int(s["index"]),
                instruction=s.get("instruction", ""),
                adds=[Piece.from_dict(p) for p in s["adds"]],
            )
            for s in d["steps"]
        ]
        return cls(build_id=d["build_id"], name=d.get("name", d["build_id"]), steps=steps)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "build_id": self.build_id,
            "name": self.name,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass
class PieceError:
    error_type: ErrorType
    expected: Optional[Piece]
    observed: Optional[Piece]
    confidence: float
    detail: Optional[str] = None   # machine-readable hint, e.g. "belongs_to_step_3"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_type": self.error_type.value,
            "expected": self.expected.to_dict() if self.expected else None,
            "observed": self.observed.to_dict() if self.observed else None,
            "confidence": self.confidence,
            "detail": self.detail,
        }

    def signature(self) -> Tuple[Any, ...]:
        return (
            self.error_type.value,
            _key(self.expected) if self.expected else None,
            _key(self.observed) if self.observed else None,
        )


def _key(p: Piece) -> Tuple[Any, ...]:
    return (p.piece_type, p.color, p.x, p.y, p.layer, p.rotation)


@dataclass
class VerificationResult:
    """Output of verifying a scene against a build step (for the guidance agent)."""

    build_id: str
    step: int
    status: Status
    confidence: float
    timestamp: float
    errors: List[PieceError] = field(default_factory=list)
    pending: List[Piece] = field(default_factory=list)  # pieces still to place this step
    reason: Optional[str] = None  # why uncertain, e.g. "hand_in_frame"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "build_id": self.build_id,
            "step": self.step,
            "status": self.status.value,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "reason": self.reason,
            "errors": [e.to_dict() for e in self.errors],
            "pending": [p.to_dict() for p in self.pending],
        }

    def signature(self) -> Tuple[Any, ...]:
        """Stable identity of this result for debouncing (ignores timestamps)."""
        return (
            self.status.value,
            tuple(sorted((str(e.signature()) for e in self.errors))),
        )
