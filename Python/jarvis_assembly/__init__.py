"""JARVIS assembly graph: static 3D builds (LEGO, furniture, CAD and mechanical assemblies) as
parts, connectors and joints, with the graph state after every step.

    from jarvis_assembly import load_assembly, check_assembly, step_states, to_task_instructions
    assembly = load_assembly("examples/assemblies/small_shelf.json")
    report = check_assembly(assembly)            # floating parts, overlaps, joints that cannot close
    states = step_states(assembly)               # per-step reference for the main model
    plan = to_task_instructions(assembly)        # what the live loop follows

Positions are derived from joints by code (``solve``), never typed in, so every state is exact
and reproducible. ``compare`` checks observed part poses (from a future pose estimator) against
a step, using relative poses, part symmetry and per-joint tolerances.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from .compare import Comparison, Finding, compare
from .generate import AssemblyGeneration, AssemblyGenerationError, GeminiBackend, generate_assembly
from .model import (
    Assembly, AssemblyFormatError, AssemblyStep, Connector, End, Joint, PartDefinition, PartInstance, Symmetry,
)
from .plan import to_task_instructions
from .pose import Pose
from .solve import Issue, Report, Solution, check_assembly, solve
from .state import StepState, describe_step, step_state, step_states


def load_assembly(path: Union[str, Path]) -> Assembly:
    return Assembly.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = [
    "Assembly", "AssemblyFormatError", "AssemblyStep", "Connector", "End", "Joint", "PartDefinition",
    "PartInstance", "Symmetry", "Pose", "Issue", "Report", "Solution", "StepState", "Comparison", "Finding",
    "AssemblyGeneration", "AssemblyGenerationError", "GeminiBackend",
    "load_assembly", "check_assembly", "solve", "step_state", "step_states", "describe_step", "compare",
    "generate_assembly", "to_task_instructions",
]
