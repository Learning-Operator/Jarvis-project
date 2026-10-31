"""Optional Flask blueprint exposing verification over HTTP.

Not imported by default (the core package has no dependencies). To enable it,
add two lines to Python/server.py:

    from jarvis_vision.api import vision_bp
    app.register_blueprint(vision_bp)

The React dev server already proxies /api to Flask, so the frontend can call
POST /api/vision/verify directly.

Request body:
    {"step": 2,
     "scene": {...SceneState...},
     "build_id": "tiny_tower"          # a file in examples/builds/, OR
     "build": {...BuildSpec...}}       # an inline build spec
Response: a VerificationResult (see schemas/verification_result.schema.json).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from flask import Blueprint, jsonify, request

from .models import BuildSpec, SceneState
from .verifier import verify

vision_bp = Blueprint("vision", __name__, url_prefix="/api/vision")

BUILDS_DIR = Path(__file__).resolve().parent.parent / "examples" / "builds"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")


def _error(message: str, status: int):
    return jsonify({"error": message}), status


@vision_bp.post("/verify")
def verify_step():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error("JSON object body required", 400)
    try:
        step = int(payload["step"])
        scene = SceneState.from_dict(payload["scene"])
        if "build" in payload:
            build = BuildSpec.from_dict(payload["build"])
        else:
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

    if not any(s.index == step for s in build.steps):
        return _error(f"build has no step {step}", 400)
    try:
        result = verify(scene, build, step)
    except ValueError as exc:  # e.g. scene and build are from different domains
        return _error(str(exc), 400)
    return jsonify(result.to_dict())
