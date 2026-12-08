"""The TaskInstructions data contract (box 2 -> box 5).

Mirrors schemas/task_instructions.schema.json. Standard library only.

Parsing is deliberately forgiving about missing optional lists and wrong step
numbers (a small LLM gets those wrong often and they carry no information) but
strict about the things the rest of the pipeline relies on: every step needs an
instruction and an expected_result, and a plan is either a real plan or a
request for clarification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

SCHEMA_VERSION = "1.0.0"
MAX_STEPS = 40
MATERIAL_KINDS = ("material", "tool")


class InstructionFormatError(ValueError):
    """The data does not match the TaskInstructions format. The message says where."""


def _text(d: Dict[str, Any], key: str, where: str, required: bool = True) -> str:
    v = d.get(key)
    if v is None:
        v = ""
    if not isinstance(v, str):
        raise InstructionFormatError(f"{where}{key}: expected text, got {type(v).__name__}")
    v = v.strip()
    if required and not v:
        raise InstructionFormatError(f"{where}{key}: must not be empty")
    return v


def _text_list(d: Dict[str, Any], key: str, where: str) -> List[str]:
    v = d.get(key)
    if v is None:
        return []
    if not isinstance(v, list):
        raise InstructionFormatError(f"{where}{key}: expected a list")
    out: List[str] = []
    for i, x in enumerate(v):
        if not isinstance(x, str):
            raise InstructionFormatError(f"{where}{key}[{i}]: expected text")
        if x.strip():
            out.append(x.strip())
    return out


def _dict_list(d: Dict[str, Any], key: str, where: str) -> List[Dict[str, Any]]:
    v = d.get(key)
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
        raise InstructionFormatError(f"{where}{key}: expected a list of objects")
    return v


@dataclass
class Material:
    name: str
    kind: str = "material"   # "material" or "tool"
    quantity: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any], where: str) -> "Material":
        kind = _text(d, "kind", where, required=False) or "material"
        if kind not in MATERIAL_KINDS:
            raise InstructionFormatError(f"{where}kind: must be one of {list(MATERIAL_KINDS)}, got {kind!r}")
        return cls(name=_text(d, "name", where), kind=kind, quantity=_text(d, "quantity", where, required=False))

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "quantity": self.quantity}


@dataclass
class Step:
    index: int                      # 1-based, always equal to position
    title: str
    instruction: str                # what the user does
    expected_result: str            # what a camera should see when it is done
    materials_used: List[str] = field(default_factory=list)
    common_mistakes: List[str] = field(default_factory=list)
    reference: str = ""             # optional: the assembly graph state after this step, as text
    pick_up: str = ""               # optional: the exact part(s) to pick up and how to tell them from similar ones
    placement: str = ""             # optional: where it goes and how it is turned
    spoken_instruction: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "index": self.index,
            "title": self.title,
            "instruction": self.instruction,
            "expected_result": self.expected_result,
            "materials_used": list(self.materials_used),
            "common_mistakes": list(self.common_mistakes),
        }
        for key in ("pick_up", "placement", "reference", "spoken_instruction"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        return out


@dataclass
class TaskInstructions:
    title: str
    goal: str
    steps: List[Step]
    materials: List[Material] = field(default_factory=list)
    safety_notes: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    needs_clarification: bool = False
    clarifying_questions: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Any) -> "TaskInstructions":
        if not isinstance(d, dict):
            raise InstructionFormatError("expected a JSON object at the top level")
        needs = d.get("needs_clarification", False)
        if not isinstance(needs, bool):
            raise InstructionFormatError("needs_clarification: expected true or false")
        questions = _text_list(d, "clarifying_questions", "")
        raw_steps = _dict_list(d, "steps", "")

        if needs:
            if not questions:
                raise InstructionFormatError("clarifying_questions: needs at least one question when needs_clarification is true")
        else:
            if not raw_steps:
                raise InstructionFormatError("steps: needs at least one step when needs_clarification is false")
            if len(raw_steps) > MAX_STEPS:
                raise InstructionFormatError(f"steps: at most {MAX_STEPS} steps, got {len(raw_steps)}")

        steps = []
        for i, s in enumerate(raw_steps, 1):
            where = f"steps[{i - 1}]."
            steps.append(Step(
                index=i,
                title=_text(s, "title", where),
                instruction=_text(s, "instruction", where),
                expected_result=_text(s, "expected_result", where),
                materials_used=_text_list(s, "materials_used", where),
                common_mistakes=_text_list(s, "common_mistakes", where),
                reference=_text(s, "reference", where, required=False),
                pick_up=_text(s, "pick_up", where, required=False),
                placement=_text(s, "placement", where, required=False),
                spoken_instruction=_text(s, "spoken_instruction", where, required=False),
            ))
        materials = [Material.from_dict(m, f"materials[{i}].") for i, m in enumerate(_dict_list(d, "materials", ""))]
        meta = d.get("meta") or {}
        if not isinstance(meta, dict):
            raise InstructionFormatError("meta: expected an object")
        return cls(
            title=_text(d, "title", "", required=not needs),
            goal=_text(d, "goal", "", required=not needs),
            steps=steps,
            materials=materials,
            safety_notes=_text_list(d, "safety_notes", ""),
            assumptions=_text_list(d, "assumptions", ""),
            needs_clarification=needs,
            clarifying_questions=questions,
            meta=dict(meta),
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "title": self.title,
            "goal": self.goal,
            "needs_clarification": self.needs_clarification,
            "clarifying_questions": list(self.clarifying_questions),
            "assumptions": list(self.assumptions),
            "materials": [m.to_dict() for m in self.materials],
            "safety_notes": list(self.safety_notes),
            "steps": [s.to_dict() for s in self.steps],
        }
        if self.meta:
            out["meta"] = dict(self.meta)
        return out

    def to_prompt_text(self) -> str:
        """Compact plain-text rendering, for pasting into the main model's prompt."""
        if self.needs_clarification:
            return "NEEDS CLARIFICATION:\n" + "\n".join(f"- {q}" for q in self.clarifying_questions)
        lines = [f"TASK: {self.title}", f"GOAL: {self.goal}"]
        if self.materials:
            lines.append("MATERIALS:")
            for m in self.materials:
                qty = f" ({m.quantity})" if m.quantity else ""
                lines.append(f"- {m.name}{qty} [{m.kind}]")
        if self.safety_notes:
            lines.append("SAFETY:")
            lines += [f"- {n}" for n in self.safety_notes]
        if self.assumptions:
            lines.append("ASSUMPTIONS:")
            lines += [f"- {a}" for a in self.assumptions]
        lines.append("STEPS:")
        for s in self.steps:
            lines.append(f"{s.index}. {s.title}: {s.instruction}")
            if s.pick_up:
                lines.append(f"   Pick up: {s.pick_up}")
            if s.placement:
                lines.append(f"   Place: {s.placement}")
            lines.append(f"   Expected result: {s.expected_result}")
            if s.common_mistakes:
                lines.append(f"   Common mistakes: {'; '.join(s.common_mistakes)}")
        return "\n".join(lines)
