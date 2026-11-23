
"""Structured context for JARVIS instruction planning."""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class PlanningContext:
    available_parts: List[Dict[str, Any]] = field(
        default_factory=list
    )
    constraints: List[str] = field(default_factory=list)
    follow_up_answers: Dict[str, str] = field(
        default_factory=dict
    )
    completed_steps: List[int] = field(default_factory=list)
    camera_observations: List[Dict[str, Any]] = field(
        default_factory=list
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available_parts": self.available_parts,
            "constraints": self.constraints,
            "follow_up_answers": self.follow_up_answers,
            "completed_steps": self.completed_steps,
            "camera_observations": self.camera_observations,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlanningContext":
        return cls(
            available_parts=data.get("available_parts", []),
            constraints=data.get("constraints", []),
            follow_up_answers=data.get("follow_up_answers", {}),
            completed_steps=data.get("completed_steps", []),
            camera_observations=data.get("camera_observations", []),
        )
