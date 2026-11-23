"""A circuit as a plan the live loop follows, and the hook that lets Jarvis's planner produce one.

    plan = to_task_instructions(circuit)       # TaskInstructions; each step carries `reference`
    plan.meta["circuit"]                       # the full circuit (round-trips with Circuit.from_dict)
    plan.meta["circuit_view"]                  # what the web page draws

    plan = plan_for_task("make an LED blink with my Arduino", backend)   # None if not a wiring task

The loop's judge and advisor already read ``Step.reference``, so a camera frame is judged against
the exact parts, holes, wires and connections of that step.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from jarvis_instructions.models import Material, Step, TaskInstructions

from .check import check_circuit
from .model import Circuit
from .report import Report
from .state import CircuitState, circuit_view, describe_step, step_states

_CIRCUIT_WORDS = re.compile(
    r"\b(arduino|breadboard|resistors?|leds?|circuits?|wiring|wire up|potentiometer|servo|ultrasonic|hc-?sr04|buzzer|"
    r"transistor|photoresistor|ldr|dht11|tmp36|jumper wires?|microcontroller|esp32|electronics?|i2c|lcd)\b", re.I)

BASE_SAFETY = "Keep the board unplugged (USB and batteries disconnected) while you wire; power it only at the step that says so."


def looks_like_circuit(text: str) -> bool:
    """Cheap first filter: does the request mention electronics at all? The generator decides for sure."""
    return bool(_CIRCUIT_WORDS.search(text or ""))


def _safety(circuit: Circuit) -> List[str]:
    notes = [BASE_SAFETY]
    types = {c.type for c in circuit.components.values()}
    if types & {"led", "rgb_led"}:
        notes.append("Never connect an LED without its resistor; it can burn out.")
    if types & {"dc_motor"}:
        notes.append("Motors take more current than an Arduino pin can give: always drive them through the transistor.")
    if types & {"battery_9v", "battery_aa_pack", "dc_supply"}:
        notes.append("Connect the battery last and disconnect it before changing any wiring.")
    notes.append("If anything gets hot or smells, unplug power at once.")
    return notes + [n for n in circuit.safety_notes if n not in notes]


def to_task_instructions(circuit: Circuit, report: Optional[Report] = None,
                         states: Optional[List[CircuitState]] = None) -> TaskInstructions:
    report = report if report is not None else check_circuit(circuit)
    states = states if states is not None else step_states(circuit, report)
    materials = [Material(name=row["name"], kind="tool" if row["type"].startswith("breadboard") else "material",
                          quantity=str(row["count"])) for row in circuit.bill_of_materials()]
    tools = list(circuit.tools)
    if any(c.part.category == "mcu" for c in circuit.components.values()):
        tools.append("USB cable for the Arduino")
    if circuit.firmware is not None:
        tools.append("computer with the Arduino IDE")
    materials += [Material(name=t, kind="tool") for t in dict.fromkeys(tools)]

    steps: List[Step] = []
    for s, st in zip(circuit.steps, states):
        used = [circuit.components[c].label for c in s.place]
        if s.wires:
            used.append("jumper wire")
        steps.append(Step(index=s.index, title=s.title, instruction=s.instruction,
                          expected_result=s.expected_result or describe_step(st), materials_used=list(dict.fromkeys(used)),
                          common_mistakes=list(s.common_mistakes), reference=st.to_prompt_text()))
    goal = circuit.behaviour or circuit.description or f"The finished {circuit.name}."
    meta: Dict[str, Any] = {k: v for k, v in circuit.meta.items() if k in ("user_prompt", "model", "generated_at", "attempts")}
    meta.update({"source": "jarvis_circuit", "circuit_id": circuit.id, "circuit": circuit.to_dict(),
                 "circuit_view": circuit_view(circuit, report), "checked": report.ok})
    return TaskInstructions(title=circuit.name, goal=goal, steps=steps, materials=materials,
                            safety_notes=_safety(circuit), assumptions=list(circuit.assumptions), meta=meta)


def describe(circuit: Circuit) -> Dict[str, Any]:
    """Everything about a circuit, in one JSON object (what /api/circuit/check returns)."""
    report = check_circuit(circuit)
    states = step_states(circuit, report)
    return {"circuit": circuit.to_dict(), "bill_of_materials": circuit.bill_of_materials(), "report": report.to_dict(),
            "states": [s.to_dict() for s in states], "view": circuit_view(circuit, report),
            "plan": to_task_instructions(circuit, report, states).to_dict()}


def default_backend(fallback: Any = None) -> Any:
    """Gemini when there is a key (it designs circuits more reliably), else the given or instruction model."""
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        from jarvis_assembly.generate import GeminiBackend
        return GeminiBackend()
    if fallback is not None:
        return fallback
    from jarvis_instructions.backends import make_backend
    return make_backend()


def plan_for_task(prompt: str, backend: Any = None, max_retries: int = 2) -> Optional[TaskInstructions]:
    """A checked circuit plan for a wiring/Arduino request, or None when the request is not one
    (the normal planner should handle it). Raises CircuitGenerationError if no usable design came back."""
    if not looks_like_circuit(prompt):
        return None
    from .generate import generate_circuit
    result = generate_circuit(prompt, default_backend(backend), max_retries=max_retries)
    if not result.fits or result.circuit is None:
        return None
    return to_task_instructions(result.circuit, result.report, result.states)


__all__ = ["to_task_instructions", "describe", "plan_for_task", "looks_like_circuit", "default_backend"]
