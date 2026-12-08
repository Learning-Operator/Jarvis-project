"""Flask blueprint for the instruction generator (box 1 -> box 2).

Enable it in Python/server.py with two lines:

    from jarvis_instructions.api import instructions_bp
    app.register_blueprint(instructions_bp)

POST /api/instructions/generate   {"prompt": "help me replace a bike inner tube", "context": {...}?}
    "context" is optional (see jarvis_instructions.context): the parts the user has (the "items" that
    /api/vision/recognize returns), their answers to follow-up questions, steps done, what the camera saw.
    A context of the wrong shape is a 400 that names the field.
    "critique" (true or false) turns the review-and-repair pass on or off for this request; without it the
    server default applies (on, unless the environment variable JARVIS_PLAN_CRITIQUE is 0). The pass adds
    one or two model calls and the outcome is in meta.critique.
    200: a TaskInstructions object (schemas/task_instructions.schema.json). If
         "needs_clarification" is true, show clarifying_questions and call again with the
         user's fuller answer.
    Errors: 400 bad request, 502 the model never produced a valid plan, 503 the LLM
    server is unreachable. The body is {"error": "..."}.
GET  /api/instructions/status     is the model ready? {"reachable", "model_installed", "message", ...}
GET  /api/instructions/examples   saved example plans (no model needed): [{"id", "title", "goal"}]
GET  /api/instructions/examples/<id>   one saved plan, same shape as /generate

Wiring and Arduino requests go to the circuit designer first (jarvis_circuit.plan_for_task): the
plan then comes back with the circuit in meta.circuit / meta.circuit_view and an exact reference
on every step. Anything it declines, or cannot design, is planned the normal way. Saved circuits
(examples/circuits) are listed with the examples as "circuit_<name>".
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from flask import Blueprint, jsonify, request

from .backends import BackendError, make_backend
from .context import PlanningContext
from .critique import critique_enabled
from .generator import GenerationError, generate_instructions
from .models import TaskInstructions
from .context import PlanningContext

instructions_bp = Blueprint("instructions", __name__, url_prefix="/api/instructions")

log = logging.getLogger(__name__)


def _circuit_planner(prompt: str, backend: Any) -> Optional[TaskInstructions]:
    from jarvis_circuit.plan import plan_for_task
    return plan_for_task(prompt, backend)


# Replaceable (tests, or to point at a different server) without touching the routes.
backend_factory = make_backend
circuit_planner: Optional[Callable[[str, Any], Optional[TaskInstructions]]] = _circuit_planner

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = ROOT / "examples" / "instructions"
CIRCUITS_DIR = ROOT / "examples" / "circuits"
_ID = re.compile(r"^[a-z0-9_]+$")


def _example_files() -> Dict[str, Path]:
    out = {p.stem: p for p in sorted(EXAMPLES_DIR.glob("*.json")) if _ID.match(p.stem)}
    out.update({f"circuit_{p.stem}": p for p in sorted(CIRCUITS_DIR.glob("*.json")) if _ID.match(p.stem)})
    return out


def _load_example(path: Path) -> TaskInstructions:
    if path.parent == CIRCUITS_DIR:
        from jarvis_circuit import load_circuit, to_task_instructions
        plan = to_task_instructions(load_circuit(path))
        plan.meta.update({"model": "saved example", "user_prompt": plan.title})
        return plan
    plan = TaskInstructions.from_dict(json.loads(path.read_text()))
    plan.meta = {"model": "saved example", "user_prompt": plan.title}
    return plan


def plan_request(prompt: Any, backend: Any, context: Optional[PlanningContext] = None,
                 critique: bool = False) -> TaskInstructions:
    """The circuit designer for wiring/Arduino requests, the normal planner for everything else
    (and whenever the circuit designer declines or fails). ``context`` and ``critique`` go to the normal planner."""
    if circuit_planner is not None and isinstance(prompt, str):
        from jarvis_circuit.plan import looks_like_circuit
        if looks_like_circuit(prompt):
            try:
                circuit_prompt = prompt
                if context is not None:
                    circuit_prompt += "\nUser context:\n" + json.dumps(context.to_dict())
                plan = circuit_planner(circuit_prompt, backend)
            except ValueError:
                raise
            except Exception as exc:          # no usable circuit: fall back to a plain plan
                log.warning("circuit designer failed, using the normal planner: %s", exc)
                plan = None
            if plan is not None:
                return plan
    return generate_instructions(prompt, backend, context=context, critique=critique)


@instructions_bp.post("/generate")
def generate():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "prompt" not in payload:
        return jsonify({"error": 'JSON body with a "prompt" field required'}), 400
    try:
        context = PlanningContext.from_dict(payload["context"]) if payload.get("context") is not None else None
        wanted = payload.get("critique")
        if wanted is not None and not isinstance(wanted, bool):
            raise ValueError("critique: expected true or false")
        plan = plan_request(payload["prompt"], backend_factory(), context, critique_enabled(wanted))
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
