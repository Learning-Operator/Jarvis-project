"""Flask blueprint for the instruction generator (box 1 -> box 2).

Enable it in Python/server.py with two lines:

    from jarvis_instructions.api import instructions_bp
    app.register_blueprint(instructions_bp)

POST /api/instructions/generate   {"prompt": "help me replace a bike inner tube"}
    200: a TaskInstructions object (schemas/task_instructions.schema.json). If
         "needs_clarification" is true, show clarifying_questions and call again with the
         user's fuller answer.
    Errors: 400 bad request, 502 the model never produced a valid plan, 503 the LLM
    server is unreachable. The body is {"error": "..."}.
GET  /api/instructions/status     is the model ready? {"reachable", "model_installed", "message", ...}
GET  /api/instructions/examples   saved example plans (no model needed): [{"id", "title", "goal"}]
GET  /api/instructions/examples/<id>   one saved plan, same shape as /generate
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from flask import Blueprint, jsonify, request

from .backends import BackendError, make_backend
from .generator import GenerationError, generate_instructions
from .models import TaskInstructions

instructions_bp = Blueprint("instructions", __name__, url_prefix="/api/instructions")

# Replaceable (tests, or to point at a different server) without touching the routes.
backend_factory = make_backend

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "instructions"
_ID = re.compile(r"^[a-z0-9_]+$")


def _example_files() -> Dict[str, Path]:
    return {p.stem: p for p in sorted(EXAMPLES_DIR.glob("*.json")) if _ID.match(p.stem)}


def _load_example(path: Path) -> TaskInstructions:
    plan = TaskInstructions.from_dict(json.loads(path.read_text()))
    plan.meta = {"model": "saved example", "user_prompt": plan.title}
    return plan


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


@instructions_bp.get("/status")
def status():
    try:
        backend = backend_factory()
    except ValueError as exc:
        return jsonify({"backend": "unconfigured", "reachable": False, "model_installed": False,
                        "message": str(exc)})
    info: Dict[str, Any] = backend.status() if hasattr(backend, "status") else {
        "backend": type(backend).__name__, "model": getattr(backend, "name", "unknown"),
        "reachable": None, "model_installed": None, "message": "Not checked."}
    return jsonify(info)


@instructions_bp.get("/examples")
def examples():
    out: List[Dict[str, str]] = []
    for name, path in _example_files().items():
        try:
            plan = _load_example(path)
        except (ValueError, OSError):
            continue          # a broken example file should not take the list down
        out.append({"id": name, "title": plan.title, "goal": plan.goal})
    return jsonify(out)


@instructions_bp.get("/examples/<name>")
def example(name: str):
    path = _example_files().get(name)
    if path is None:
        return jsonify({"error": f"no saved example named {name!r}"}), 404
    try:
        return jsonify(_load_example(path).to_dict())
    except (ValueError, OSError) as exc:
        return jsonify({"error": f"saved example is unreadable: {exc}"}), 500
