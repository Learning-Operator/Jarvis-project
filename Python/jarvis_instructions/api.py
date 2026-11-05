"""Optional Flask blueprint: POST /api/instructions/generate.

Not imported by default. To enable it, add two lines to Python/server.py:

    from jarvis_instructions.api import instructions_bp
    app.register_blueprint(instructions_bp)

Request body:  {"prompt": "help me replace a bike inner tube"}
Response 200:  a TaskInstructions object (see schemas/task_instructions.schema.json).
               If "needs_clarification" is true, show clarifying_questions to the user
               and call again with their fuller answer.
Errors:        400 bad request, 502 the model never produced a valid plan,
               503 the LLM server is unreachable. Body is {"error": "..."}.
"""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from .backends import BackendError, OpenAICompatBackend
from .generator import GenerationError, generate_instructions

instructions_bp = Blueprint("instructions", __name__, url_prefix="/api/instructions")

# Replaceable (tests, or to point at a different server) without touching the route.
backend_factory = OpenAICompatBackend


@instructions_bp.post("/generate")
def generate():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "prompt" not in payload:
        return jsonify({"error": 'JSON body with a "prompt" field required'}), 400
    try:
        plan = generate_instructions(payload["prompt"], backend_factory())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except GenerationError as exc:
        return jsonify({"error": str(exc)}), 502
    except BackendError as exc:
        return jsonify({"error": str(exc)}), 503
    return jsonify(plan.to_dict())
