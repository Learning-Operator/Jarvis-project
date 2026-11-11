"""Did the person do this step? A photo of their work goes to the vision model with the step's text.

This is the model's judgement, not a deterministic check, and the result says so. (The LEGO and
breadboard checkers are exact but need positions read from a photo, which Jarvis cannot do yet.)
"""
from __future__ import annotations

import json
from typing import Any, Dict

from .models import BuildSpec
from .perception import _strip_fences


def step_prompt(build: BuildSpec, step: int) -> str:
    done = [f"{s.index}. {s.instruction}" for s in build.steps if s.index < step]
    this = next(s for s in build.steps if s.index == step)
    nxt = next((s for s in build.steps if s.index == step + 1), None)
    parts = ", ".join(f"{e.attributes.get('count', 1)} x {e.kind.replace('_', ' ')}" for e in this.adds) or "none"
    lines = [
        "You are checking someone's progress on a hands-on project from one photo of their workspace.",
        f"Project: {build.name}",
        "Steps already finished:" if done else "No steps are finished yet.",
        *done,
        f"Current step {step} of {len(build.steps)}: {this.instruction}",
        f"Parts this step uses: {parts}",
    ]
    if nxt:
        lines.append(f"The step after: {nxt.instruction}")
    lines += [
        "",
        "Look only at what is visible. If the photo cannot show whether the step is done, say so, do not guess.",
        'Reply with JSON only: {"step_done": true or false or null, "confidence": 0.0 to 1.0,',
        ' "what_i_see": "one or two sentences", "problem": "what is wrong or missing, or null",',
        ' "fix": "the single next thing to do to correct it, or null"}',
        "Use null for step_done when the photo is unclear or does not show the work.",
    ]
    return "\n".join(lines)


def parse_step_check(text: str) -> Dict[str, Any]:
    try:
        data = json.loads(_strip_fences(text))
    except json.JSONDecodeError as exc:
        raise ValueError(f"the model did not return valid JSON ({exc.msg})") from None
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    done = data.get("step_done")
    try:
        conf = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        conf = 0.0
    clean = lambda v: str(v).strip() if v not in (None, "", "null") else None
    return {"step_done": done if isinstance(done, bool) else None, "confidence": conf,
            "what_i_see": clean(data.get("what_i_see")) or "", "problem": clean(data.get("problem")),
            "fix": clean(data.get("fix")), "method": "model judgement from one photo, not a measurement"}


def check_step(recognizer, image: bytes, mime: str, build: BuildSpec, step: int) -> Dict[str, Any]:
    if not any(s.index == step for s in build.steps):
        raise ValueError(f"the build has no step {step}")
    return parse_step_check(recognizer.ask_about_image(image, mime, step_prompt(build, step)))
