"""The main model as a loop advisor: Gemini, through jarvis_vision.llm_guidance.

    engine = LoopEngine(pipeline, advisor=GeminiAdvisor())

Needs GEMINI_API_KEY (``GEMINI_MODEL`` picks the model, default gemini-3.8-flash), or OPENAI_API_KEY
with JARVIS_MAIN_PROVIDER=openai (see ``providers``).
The call has a short timeout and one retry; if it fails, the engine answers with the
rule-based ``fallback_advice`` instead, so the user always hears something.
"""
from __future__ import annotations

from typing import Any, Optional

from jarvis_vision.llm_guidance import FeedbackMode, build_prompt, query_llm

from .providers import make_client

from .advice import AdviceRequest


class GeminiAdvisor:
    def __init__(self, model: Optional[str] = None, client: Any = None, timeout: float = 15.0) -> None:
        """``client``: anything with ``complete(prompt, temperature) -> str``; a Gemini client by default.
        Raises RuntimeError if there is no API key."""
        self.client = client or make_client(model, timeout=timeout)
        self.name = str(getattr(self.client, "model", None) or model or "gemini")

    def prompt(self, request: AdviceRequest) -> str:
        if request.result is None:
            mode = FeedbackMode.AUDIO
        else:
            mode = FeedbackMode.COMBINED if request.narration else FeedbackMode.VISION
        history = request.history
        if request.narration and history and history[-1] == ("user", request.narration):
            history = history[:-1]  # the engine has already recorded what was just said
        instruction = request.step.instruction
        expected = getattr(request.step, "expected_result", "")  # plan steps say what the camera should see
        if expected:
            instruction += f"\nWhen this step is done the camera should see: {expected}"
        mistakes = getattr(request.step, "common_mistakes", None)
        if mistakes:
            instruction += "\nMistakes people often make here: " + "; ".join(mistakes)
        reference = getattr(request.step, "reference", "")  # assembly plans: the graph state after this step
        if reference:
            instruction += "\nReference model of the build after this step:\n" + reference
        return build_prompt(request.result, request.narration, instruction, mode,
                            task=request.build.name, step=request.step.index,
                            total_steps=len(request.build.steps), trigger=request.trigger, history=history)

    def advise(self, request: AdviceRequest) -> str:
        return query_llm(self.prompt(request), client=self.client)
