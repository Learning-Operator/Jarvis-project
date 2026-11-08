"""What the loop asks the main model, and the rule-based answer used when there is no model.

An *advisor* is anything with a ``name`` and ``advise(request) -> str``. The main
model (Gemini, via jarvis_vision.llm_guidance) gets an adapter later; until then,
and whenever the model fails, ``fallback_advice`` answers from the verifier's
result alone. The vision verdict is never decided here, only worded.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

from jarvis_vision.check import describe, explain
from jarvis_vision.models import BuildSpec, Status, StepSpec, VerificationResult

TRIGGERS = ("vision", "speech", "idle")


@dataclass(frozen=True)
class AdviceRequest:
    build: BuildSpec
    step: StepSpec
    trigger: str                                 # one of TRIGGERS
    result: Optional[VerificationResult] = None  # latest stable result for this step, if any
    narration: str = ""                          # what the user said (speech trigger)
    history: Tuple[Tuple[str, str], ...] = ()    # recent ("user" | "jarvis", text), oldest first


class Advisor(Protocol):
    name: str

    def advise(self, request: AdviceRequest) -> str:
        ...


def fallback_advice(request: AdviceRequest) -> str:
    """Advice from the verifier's result and the step text, no model needed."""
    result, step = request.result, request.step
    if result is not None:
        if result.status == Status.INCORRECT and result.errors:
            return explain(result.errors[0])
        if result.status == Status.IN_PROGRESS and result.pending:
            return f"Next, place the {describe(result.pending[0])}."
    return f"Step {step.index}: {step.instruction}" if step.instruction else f"Keep going with step {step.index}."
