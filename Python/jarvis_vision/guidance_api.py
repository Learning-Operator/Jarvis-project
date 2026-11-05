"""Flask blueprint for the main model: verify a scene, then word the advice.

POST /api/guidance/feedback
    {"step": 2,
     "scene": {...SceneState...},
     "build_id": "tiny_tower",
     "narration": "is this the right brick?"}      # optional
Response: {"status", "feedback", "source", ..., "verification": {...VerificationResult...}}
"""
from __future__ import annotations

import json

from flask import Blueprint, current_app, jsonify, request

from .api import BUILDS_DIR, _SAFE_ID, _error
from .llm_guidance import generate_feedback
from .models import BuildSpec, SceneState
from .verifier import verify

guidance_bp = Blueprint("guidance", __name__, url_prefix="/api/guidance")

MAX_NARRATION_CHARS = 2000


@guidance_bp.post("/feedback")
def feedback():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error("JSON object body required", 400)
    narration = str(payload.get("narration") or "")
    if len(narration) > MAX_NARRATION_CHARS:
        return _error("narration is too long", 400)
    try:
        step = int(payload["step"])
        scene = SceneState.from_dict(payload["scene"])
        build_id = str(payload["build_id"])
        if not _SAFE_ID.match(build_id):
            return _error("invalid build_id", 400)
        path = BUILDS_DIR / f"{build_id}.json"
        if not path.is_file():
            return _error(f"unknown build_id: {build_id}", 404)
        build = BuildSpec.from_dict(json.loads(path.read_text()))
    except KeyError as exc:
        return _error(f"missing or malformed field: {exc.args[0]}", 400)
    except (TypeError, ValueError, AttributeError) as exc:
        return _error(f"invalid request: {exc}", 400)

    spec = next((s for s in build.steps if s.index == step), None)
    if spec is None:
        return _error(f"build has no step {step}", 400)
    try:
        result = verify(scene, build, step)
    except ValueError as exc:
        return _error(str(exc), 400)
    entry = generate_feedback(result, narration, spec.instruction,
                              backend=current_app.config.get("JARVIS_LLM_BACKEND"))
    return jsonify({**entry, "verification": result.to_dict()})
