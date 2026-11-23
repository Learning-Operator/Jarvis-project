"""JARVIS circuit model: wiring and Arduino projects as library parts, nets, a breadboard layout,
build steps and a sketch, with the state after every step. Separate from jarvis_assembly (rigid 3D
builds): a circuit is defined by what is electrically joined, not by where parts sit in space.

    from jarvis_circuit import load_circuit, check_circuit, step_states, to_task_instructions
    circuit = load_circuit("examples/circuits/blink_led.json")   # lays out the board if needed
    report = check_circuit(circuit)          # wrong columns, shorts, LEDs without resistors, sketch vs wiring
    states = step_states(circuit)            # per-step reference for the main model
    plan = to_task_instructions(circuit)     # what the live loop follows

Jarvis's planner (``/api/instructions/generate`` and ``jarvis_loop.live --task``) sends wiring and
Arduino requests through ``plan_for_task`` first, so those projects come back with this model attached.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from .check import check_circuit, check_design
from .compare import Comparison, Finding, compare
from .connectivity import NetView, intended, physical
from .generate import CircuitGeneration, CircuitGenerationError, generate_circuit
from .layout import LayoutError, complete
from .library import CircuitFormatError, Library, default_library, parse_value
from .model import Circuit, Component, Firmware, Layout, Net, PinRef, Step, Wire
from .plan import describe, looks_like_circuit, plan_for_task, to_task_instructions
from .report import Issue, Report
from .state import CircuitState, circuit_view, step_state, step_states


def load_circuit(path: Union[str, Path], layout: bool = True) -> Circuit:
    circuit = Circuit.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    return complete(circuit) if layout else circuit


def circuit_from_dict(data, layout: bool = True) -> Circuit:
    circuit = Circuit.from_dict(data)
    return complete(circuit) if layout else circuit


__all__ = [
    "Circuit", "Component", "Net", "PinRef", "Layout", "Wire", "Step", "Firmware", "Library", "NetView",
    "CircuitFormatError", "LayoutError", "CircuitGenerationError", "Issue", "Report", "CircuitState",
    "Comparison", "Finding", "CircuitGeneration",
    "load_circuit", "circuit_from_dict", "complete", "check_circuit", "check_design", "step_state", "step_states",
    "circuit_view", "compare", "intended", "physical", "to_task_instructions", "describe", "plan_for_task",
    "looks_like_circuit", "generate_circuit", "default_library", "parse_value",
]
