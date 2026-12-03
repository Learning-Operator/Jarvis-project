"""Flask blueprint for the circuit model. Registered in Python/server.py.

GET  /api/circuit/status             {"ready", "backend", "message"}: can /generate run?
GET  /api/circuit/library            {"parts": [{"id", "name", "category", "mount", "pins", "params"}], "boards": [...]}
POST /api/circuit/generate           {"prompt": "make an LED blink with my Arduino"}
         200: {"fits": false, "reason"} when it is not a wiring project, or {"fits": true, "circuit",
              "bill_of_materials", "report", "states", "view", "plan"}. "plan" is a TaskInstructions
              object POST /api/loop/sessions accepts as is; each step carries its state in "reference".
         400 bad request, 502 no usable circuit, 503 no model available.
POST /api/circuit/check              {"circuit": {...}}: lays out the board if needed; same fields as /generate.
POST /api/circuit/compare            {"circuit", "step", "observed": {"placements": {...}, "wires": [...]}}
GET  /api/circuit/examples           [{"id", "name"}]
GET  /api/circuit/examples/<id>      one of them, in the /check shape

Wiring and Arduino requests typed into Jarvis's planner (/api/instructions/generate) come through
here automatically; see jarvis_circuit.plan.plan_for_task.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from flask import Blueprint, jsonify, request

from .compare import compare
from .generate import CircuitGenerationError, generate_circuit
from .layout import complete
from .library import CircuitFormatError, default_library
from .model import Circuit
from .plan import default_backend, describe

circuit_bp = Blueprint("circuit", __name__, url_prefix="/api/circuit")

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "circuits"
_ID = re.compile(r"^[a-z0-9_]+$")

backend_factory = default_backend          # replaceable in tests


def _error(message: str, status: int):
    return jsonify({"error": message}), status


def _examples():
    return {p.stem: p for p in sorted(EXAMPLES_DIR.glob("*.json")) if _ID.match(p.stem)}


def load_example(path: Path) -> Circuit:
    return complete(Circuit.from_dict(json.loads(path.read_text(encoding="utf-8"))))


@circuit_bp.get("/status")
def status():
    try:
        backend = backend_factory()
    except Exception as exc:
        return jsonify({"ready": False, "backend": None, "message": str(exc)})
    return jsonify({"ready": True, "backend": getattr(backend, "name", type(backend).__name__),
                    "message": "Ready to design circuits."})


@circuit_bp.get("/library")
def library():
    lib = default_library()
    parts = [{"id": p.id, "name": p.name, "category": p.category, "mount": p.mount, "notes": p.notes,
              "pins": [pd.to_dict() for pd in p.pins], "params": p.params} for p in lib.parts.values()]
    return jsonify({"parts": parts, "boards": [b.to_dict() for b in lib.boards.values()]})


@circuit_bp.post("/generate")
def generate():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "prompt" not in payload:
        return _error('JSON body with a "prompt" field required', 400)
    try:
        backend = backend_factory()
    except Exception as exc:
        return _error(f"no model available to design the circuit: {exc}", 503)
    try:
        result = generate_circuit(payload["prompt"], backend)
    except ValueError as exc:
        return _error(str(exc), 400)
    except CircuitGenerationError as exc:
        return _error(str(exc), 502)
    except RuntimeError as exc:
        return _error(str(exc), 503)
    if result.circuit is None:
        return jsonify(result.to_dict())
    return jsonify({"fits": True, "reason": result.reason, "attempts": result.attempts, **describe(result.circuit)})


@circuit_bp.post("/check")
def check():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "circuit" not in payload:
        return _error('JSON body with a "circuit" field required', 400)
    try:
        return jsonify(describe(complete(Circuit.from_dict(payload["circuit"]))))
    except CircuitFormatError as exc:
        return _error(str(exc), 400)


@circuit_bp.post("/compare")
def compare_route():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("observed"), dict):
        return _error('JSON body with "circuit", "step" and "observed" required', 400)
    try:
        circuit = complete(Circuit.from_dict(payload.get("circuit")))
        step = int(payload.get("step", len(circuit.steps)))
        return jsonify(compare(circuit, step, payload["observed"]).to_dict())
    except (CircuitFormatError, ValueError, TypeError) as exc:
        return _error(str(exc), 400)


@circuit_bp.get("/examples")
def examples():
    out = []
    for eid, path in _examples().items():
        try:
            out.append({"id": eid, "name": load_example(path).name})
        except (OSError, ValueError, KeyError):
            continue
    return jsonify(out)


@circuit_bp.get("/examples/<eid>")
def example(eid: str):
    path = _examples().get(eid)
    if path is None:
        return _error(f"no saved circuit named {eid!r}", 404)
    try:
        return jsonify(describe(load_example(path)))
    except (OSError, ValueError, KeyError) as exc:
        return _error(f"saved circuit is unreadable: {exc}", 500)


__all__ = ["circuit_bp", "load_example", "EXAMPLES_DIR"]
