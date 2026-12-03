"""Flask blueprint for the assembly graph. Registered in Python/server.py.

GET  /api/assembly/status            {"ready", "backend", "message"}: can /generate run?
POST /api/assembly/generate          {"prompt": "build a small two-shelf bookcase"}
         200: {"fits": false, "reason"} when the task is not a static 3D assembly (use the normal
              planner instead), or {"fits": true, "assembly", "bill_of_materials", "report", "states",
              "plan", "attempts"}. "plan" is a TaskInstructions object the live loop accepts as is
              (POST /api/loop/sessions {"plan": ...}); each step carries its graph state in "reference".
         400 bad request, 502 the model never produced a usable assembly, 503 no model available.
POST /api/assembly/check             {"assembly": {...}}: same fields as a generated one, no model needed.
POST /api/assembly/compare           {"assembly", "step", "observed": {"<instance id>": {"position", "rotation"}}}
GET  /api/assembly/examples          [{"id", "name", "category"}]: saved assemblies and converted LEGO builds
GET  /api/assembly/examples/<id>     one of them, in the /check shape
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict

from flask import Blueprint, jsonify, request

from .compare import compare
from .generate import AssemblyGenerationError, GeminiBackend, generate_assembly
from .model import Assembly, AssemblyFormatError
from .plan import to_task_instructions
from .pose import Pose
from .solve import check_assembly
from .state import step_states

assembly_bp = Blueprint("assembly", __name__, url_prefix="/api/assembly")

ROOT = Path(__file__).resolve().parent.parent
ASSEMBLIES_DIR = ROOT / "examples" / "assemblies"
BUILDS_DIR = ROOT / "examples" / "builds"
_ID = re.compile(r"^[a-z0-9_]+$")


def make_backend() -> Any:
    """Gemini when there is a key (it handles 3D layout far better), else the instruction model."""
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return GeminiBackend()
    from jarvis_instructions.backends import make_backend as instruction_backend
    return instruction_backend()


backend_factory = make_backend      # replaceable in tests


def _error(message: str, status: int):
    return jsonify({"error": message}), status


def describe(assembly: Assembly) -> Dict[str, Any]:
    report = check_assembly(assembly)
    states = step_states(assembly)
    return {"assembly": assembly.to_dict(), "bill_of_materials": assembly.bill_of_materials(),
            "report": report.to_dict(), "states": [s.to_dict() for s in states],
            "plan": to_task_instructions(assembly, states).to_dict()}


def _examples() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for p in sorted(ASSEMBLIES_DIR.glob("*.json")):
        if _ID.match(p.stem):
            out[p.stem] = ("assembly", p)
    for p in sorted(BUILDS_DIR.glob("*.json")):
        try:
            if json.loads(p.read_text(encoding="utf-8")).get("domain") == "lego" and _ID.match(p.stem):
                out[f"lego_{p.stem}"] = ("lego", p)
        except (OSError, ValueError):
            continue
    return out


def _load_example(kind: str, path: Path) -> Assembly:
    data = json.loads(path.read_text(encoding="utf-8"))
    if kind == "lego":
        from jarvis_vision.models import BuildSpec
        from .lego import from_buildspec
        return from_buildspec(BuildSpec.from_dict(data))
    return Assembly.from_dict(data)


@assembly_bp.get("/status")
def status():
    try:
        backend = backend_factory()
    except Exception as exc:  # no key and no instruction server configured
        return jsonify({"ready": False, "backend": None, "message": str(exc)})
    return jsonify({"ready": True, "backend": getattr(backend, "name", type(backend).__name__),
                    "message": "Ready to design assemblies."})


@assembly_bp.post("/generate")
def generate():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "prompt" not in payload:
        return _error('JSON body with a "prompt" field required', 400)
    try:
        backend = backend_factory()
    except Exception as exc:
        return _error(f"no model available to design the assembly: {exc}", 503)
    try:
        result = generate_assembly(payload["prompt"], backend)
    except ValueError as exc:
        return _error(str(exc), 400)
    except AssemblyGenerationError as exc:
        return _error(str(exc), 502)
    except RuntimeError as exc:      # the model could not be reached (GeminiError, BackendError)
        return _error(str(exc), 503)
    out = result.to_dict()
    if result.assembly is not None:
        out["plan"] = to_task_instructions(result.assembly, result.states).to_dict()
    return jsonify(out)


@assembly_bp.post("/check")
def check():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "assembly" not in payload:
        return _error('JSON body with an "assembly" field required', 400)
    try:
        return jsonify(describe(Assembly.from_dict(payload["assembly"])))
    except AssemblyFormatError as exc:
        return _error(str(exc), 400)


@assembly_bp.post("/compare")
def compare_route():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("observed"), dict):
        return _error('JSON body with "assembly", "step" and "observed" required', 400)
    try:
        assembly = Assembly.from_dict(payload.get("assembly"))
        step = int(payload.get("step", len(assembly.steps)))
        if not 1 <= step <= len(assembly.steps):
            raise ValueError(f"step must be 1 to {len(assembly.steps)}")
        observed = {k: Pose.from_dict(v, f"observed.{k}") for k, v in payload["observed"].items()}
    except (AssemblyFormatError, ValueError, TypeError) as exc:
        return _error(str(exc), 400)
    return jsonify(compare(assembly, step, observed).to_dict())


@assembly_bp.get("/examples")
def examples():
    out = []
    for eid, (kind, path) in _examples().items():
        try:
            a = _load_example(kind, path)
        except (OSError, ValueError, KeyError):
            continue      # a broken file should not take the list down
        out.append({"id": eid, "name": a.name, "category": a.category})
    return jsonify(out)


@assembly_bp.get("/examples/<eid>")
def example(eid: str):
    found = _examples().get(eid)
    if found is None:
        return _error(f"no saved assembly named {eid!r}", 404)
    try:
        return jsonify(describe(_load_example(*found)))
    except (OSError, ValueError, KeyError) as exc:
        return _error(f"saved assembly is unreadable: {exc}", 500)
