"""What JARVIS knows about the person and their workspace, for planning and live guidance.

Shapes (every field is optional):

    available_parts     [{"kind": "brick_2x4", "attributes": {"color": "red"}, "count": 3}, ...]
                        the same objects /api/vision/recognize returns as "items" (also accepted as "items")
    follow_up_answers   {"What size?": "About a hand span."}      question -> the user's answer
    completed_steps     [1, 2]                                    steps already done
    camera_observations [{"step": 2, "seen": "two red bricks side by side"}, ...]   oldest first
    constraints         ["no tools", "kid-safe"]

``from_dict`` raises ValueError naming the field when a shape is wrong, so an API can answer 400.
``to_prompt_text`` is how the model sees it: readable sections, never raw JSON. Text that came from
the user or the camera is data; the prompt says so, and tags that could close the fence are removed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

from jarvis_vision.perception import normalize_name

MAX_PARTS = 100
MAX_ANSWERS = 8
MAX_OBSERVATIONS = 5
MAX_TEXT = 300
_FENCE = re.compile(r"</?\s*(context|request)\s*>", re.I)


def _clean(text: Any, limit: int = MAX_TEXT) -> str:
    """One line of user or camera text, safe to put inside the <context> fence."""
    text = _FENCE.sub("", " ".join(str(text).split()))
    return text if len(text) <= limit else text[: limit - 3] + "..."


def part_name(item: Dict[str, Any]) -> str:
    """'red brick_2x4': color (and value) first, then the kind. The one name used to match parts."""
    attrs = item.get("attributes") or {}
    words = [normalize_name(attrs[k]) for k in ("color", "value") if attrs.get(k)]
    return " ".join(words + [normalize_name(item["kind"])])


def _parts(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError("available_parts: expected a list")
    out = []
    for i, p in enumerate(raw):
        where = f"available_parts[{i}]"
        if not isinstance(p, dict) or not isinstance(p.get("kind"), str) or not p["kind"].strip():
            raise ValueError(f"{where}: expected an object with a text 'kind'")
        attrs = p.get("attributes") or {}
        if not isinstance(attrs, dict):
            raise ValueError(f"{where}.attributes: expected an object")
        try:
            count = int(p.get("count", 1))
        except (TypeError, ValueError):
            raise ValueError(f"{where}.count: expected a whole number") from None
        if count < 1:
            raise ValueError(f"{where}.count: must be at least 1")
        out.append({"kind": p["kind"].strip(), "attributes": dict(attrs), "count": count})
    return out


@dataclass
class PlanningContext:
    available_parts: List[Dict[str, Any]] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    follow_up_answers: Dict[str, str] = field(default_factory=dict)
    completed_steps: List[int] = field(default_factory=list)
    camera_observations: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available_parts": self.available_parts,
            "constraints": self.constraints,
            "follow_up_answers": self.follow_up_answers,
            "completed_steps": self.completed_steps,
            "camera_observations": self.camera_observations,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "PlanningContext":
        if not isinstance(data, dict):
            raise ValueError("context: expected an object")
        parts = _parts(data.get("available_parts", data.get("items", [])) or [])

        constraints = data.get("constraints") or []
        if not isinstance(constraints, list) or not all(isinstance(c, str) for c in constraints):
            raise ValueError("constraints: expected a list of text")

        answers = data.get("follow_up_answers") or {}
        if not isinstance(answers, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in answers.items()):
            raise ValueError("follow_up_answers: expected an object of question -> answer text")

        done = data.get("completed_steps") or []
        if not isinstance(done, list) or not all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in done):
            raise ValueError("completed_steps: expected a list of step numbers (1 or more)")

        seen = data.get("camera_observations") or []
        if not isinstance(seen, list) or not all(isinstance(o, dict) and isinstance(o.get("seen"), str) for o in seen):
            raise ValueError("camera_observations: expected a list of {step, seen}")

        return cls(available_parts=parts, constraints=list(constraints), follow_up_answers=dict(answers),
                   completed_steps=sorted(set(done)), camera_observations=[dict(o) for o in seen])

    def parts_by_name(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for p in self.available_parts:
            name = part_name(p)
            counts[name] = counts.get(name, 0) + int(p.get("count", 1))
        return counts

    def parts_text(self) -> str:
        """Just the parts section (the live judge reuses it); empty when no parts are known."""
        counts = self.parts_by_name()
        if not counts:
            return ""
        lines = ["PARTS THE USER HAS (use these exact names, never more than the count):"]
        lines += [f"- {name}: {n}" for name, n in list(counts.items())[:MAX_PARTS]]
        if len(counts) > MAX_PARTS:
            lines.append(f"- ...and {len(counts) - MAX_PARTS} more kinds")
        return "\n".join(lines)

    def to_prompt_text(self) -> str:
        sections: List[str] = []
        if self.available_parts:
            sections.append(self.parts_text())
        if self.follow_up_answers:
            lines = ["THE USER ANSWERED:"]
            for q, a in list(self.follow_up_answers.items())[:MAX_ANSWERS]:
                lines.append(f"Q: {_clean(q)}\nA: {_clean(a)}")
            sections.append("\n".join(lines))
        if self.completed_steps:
            sections.append("ALREADY DONE: step " + ", ".join(str(n) for n in self.completed_steps))
        if self.camera_observations:
            lines = ["THE CAMERA LAST SAW:"]
            for o in self.camera_observations[-MAX_OBSERVATIONS:]:
                step = f"step {o['step']}: " if isinstance(o.get("step"), int) else ""
                lines.append(f"- {step}{_clean(o['seen'])}")
            sections.append("\n".join(lines))
        if self.constraints:
            sections.append("CONSTRAINTS: " + "; ".join(_clean(c) for c in self.constraints))
        return "\n\n".join(sections)
