"""An assembly as a plan the live loop can follow (jarvis_instructions.TaskInstructions).

Each step keeps the text a person reads, and gains ``reference``: the graph state after that step
(``StepState.to_prompt_text``). The loop's step judge and advisor put it in front of the main model,
so it judges a photo against exact parts, positions, orientations and joints, not only a sentence.

    plan = to_task_instructions(assembly)
    pipeline = PlanPipeline(plan, GeminiStepJudge())          # jarvis_loop, unchanged
"""
from __future__ import annotations

from typing import List, Optional

from jarvis_instructions.models import Material, Step, TaskInstructions

from .model import Assembly
from .state import StepState, describe_step, step_states


def to_task_instructions(assembly: Assembly, states: Optional[List[StepState]] = None) -> TaskInstructions:
    states = states or step_states(assembly)
    materials: List[Material] = []
    for row in assembly.bill_of_materials():
        name = row.get("name") or row.get("hardware")
        materials.append(Material(name=name, kind="material", quantity=str(row["count"])))
    materials += [Material(name=t, kind="tool") for t in assembly.tools]

    steps: List[Step] = []
    for s, st in zip(assembly.steps, states):
        used = [assembly.label(i) for i in s.adds]
        for jid in s.joints:
            used += [h["name"] for h in assembly.joints[jid].hardware]
        steps.append(Step(
            index=s.index, title=s.title, instruction=s.instruction,
            expected_result=s.expected_result or describe_step(st),
            materials_used=list(dict.fromkeys(used)), common_mistakes=list(s.common_mistakes),
            reference=st.to_prompt_text()))
    return TaskInstructions(
        title=assembly.name, goal=assembly.description or f"The finished {assembly.name}.", steps=steps,
        materials=materials, safety_notes=list(assembly.safety_notes), assumptions=list(assembly.assumptions),
        meta={**{k: v for k, v in assembly.meta.items() if k in ("user_prompt", "model", "generated_at")},
              "assembly_id": assembly.id, "source": "jarvis_assembly"})


__all__ = ["to_task_instructions"]
