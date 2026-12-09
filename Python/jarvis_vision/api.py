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

POST /api/vision/recognize   (multipart form)
    file      : a photo or a short video of the parts you have   (required)
    target    : optional photo/video of the finished thing; its parts become what is needed
    build_id  : optional saved build to compare against (ignored if target is given)
    step      : optional, only the parts needed through this step of the build
Response: {"items": [{kind, attributes, count, confidence}], "hand_present": bool,
           "notes": [...], "comparison": {...} | null, "need_source": "target"|"build"|null,
           "model": str, "trace": [{id, title, detail, ms}],
           "sightings": [{frame, kind, attributes, confidence, box}],   # box = [ymin,xmin,ymax,xmax] 0..1
           "target_items": [...]}

GET /api/vision/builds: saved builds that can be compared against: [{id, name, parts}]
GET /api/vision/builds/<id>: one saved build in full (steps and parts), for drawing it in 3D

POST /api/vision/options   (JSON)  {"items": [{kind, attributes, count, confidence}], "generate": bool, "n": 4}
    "What can I build with these?" Returns
    {"library": [{id, name, parts, missing, complete, build}],     # saved builds, best fit first
     "generated": [{id, name, description, parts, warnings, build}],  # model-designed, all checked
     "notes": [...]}
    generated is only filled when generate is true (it costs a model call).
Needs GEMINI_API_KEY in the server's environment.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import os
import tempfile
import time

from flask import Blueprint, current_app, jsonify, request

from .gemini import GeminiError
from .recognizers import make_recognizer, missing_key_message
from .inventory import compare, need_from_build
from .designcheck import check_design
from .adapters import get_adapter, known_domains
from .designer import propose_designs
from .solid import estimate_sizes
from .stepcheck import check_step
from .models import BuildSpec, SceneState
from .perception import InventoryItem, normalize_name as normalize_kind, to_inventory
from .recognize import recognize_files, vocabulary_of
from .verifier import verify
from .video import IMAGE_EXT, MIME, VIDEO_EXT, VideoError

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


MAX_UPLOAD_BYTES = 40 * 1024 * 1024


def _load_build(build_id: str):
    if not _SAFE_ID.match(build_id):
        raise ValueError("invalid build_id")
    path = BUILDS_DIR / f"{build_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"unknown build_id: {build_id}")
    return BuildSpec.from_dict(json.loads(path.read_text()))


@vision_bp.get("/builds")
def list_builds():
    out = []
    for path in sorted(BUILDS_DIR.glob("*.json")):
        try:
            b = BuildSpec.from_dict(json.loads(path.read_text()))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        out.append({"id": path.stem, "name": b.name, "parts": len(b.expected_through(len(b.steps)))})
    return jsonify(out)


def _read_upload(storage, what: str):
    ext = os.path.splitext(storage.filename or "")[1].lower()
    if ext not in IMAGE_EXT | VIDEO_EXT:
        raise ValueError(f"unsupported {what} file type {ext or '(none)'}")
    data = storage.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise OverflowError(f"{what} file too large (40 MB max)")
    return data, ext


def _size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{max(1, n // 1000)} KB"


def _run(data: bytes, ext: str, recognizer, vocabulary, trace: list, label: str, hint=None, additional=None):
    """Recognize one upload, appending the real steps taken to ``trace``."""
    kind = "video" if ext in VIDEO_EXT else "photo"
    before = dict(getattr(recognizer, "stats", {}) or {})
    t0 = time.perf_counter()
    # Closed before reading: on Windows an open NamedTemporaryFile cannot be opened again by name.
    fd, tmp_path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(data)
        if additional:
            if ext in VIDEO_EXT:raise ValueError("Use still photos when selecting multiple parts views")
            from .gemini import build_prompt
            from .perception import parse_recognition
            from .photo_evidence import normalized_parts_views
            views=normalized_parts_views([(data,ext),*additional])
            complete=getattr(recognizer,"complete_with_images",None)
            if not callable(complete):raise ValueError("This vision provider cannot scan multiple photos together")
            prompt=build_prompt(vocabulary,hint) + (
                "\nThese photos show ONE collection of physical parts from multiple views. "
                "Return ONE consolidated inventory. Count the same physical part only once across views; "
                "do not sum repeated sightings. Include distinct parts visible only in later photos. "
                "Bounding boxes must refer only to the FIRST overview image. Set box to null for a "
                "part visible only in another view. Different angles may reveal hidden surfaces; "
                "do not confuse another angle with a second copy of the same assembled section.")
            recs=[parse_recognition(complete(prompt,images=views,temperature=.1))]
            sources=[tmp_path]
        else:
            recs, sources = recognize_files([tmp_path], recognizer, frames=6, vocabulary=vocabulary, hint=hint)
    finally:
        os.unlink(tmp_path)
    ms = int((time.perf_counter() - t0) * 1000)
    st = getattr(recognizer, "stats", {}) or {}
    calls = st.get("calls", 0) - before.get("calls", 0)
    retries = st.get("retries", 0) - before.get("retries", 0)
    model = st.get("model") or getattr(recognizer, "model", "the vision model")
    trace.append({"id": f"{label}-received", "title": f"Got the {label} {kind}",
                  "detail": f"{_size(len(data))}", "ms": None})
    if kind == "video":
        trace.append({"id": f"{label}-frames", "title": "Picked frames from the video",
                      "detail": f"{len(recs)} evenly spaced stills", "ms": None})
    detail = f"{model}: {calls} request{'s' if calls != 1 else ''}"
    if retries:
        detail += f", {retries} retried because the model was busy"
    if st.get("fallback_used"):
        detail += ", used the backup model"
    trace.append({"id": f"{label}-model", "title": "Asked the vision model what it sees",
                  "detail": detail, "ms": ms})
    return recs, model


@vision_bp.post("/recognize")
def recognize():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return _error("a 'file' upload (photo or video) is required", 400)
    try:
        data, ext = _read_upload(upload, "photo")
        target_up = request.files.get("target")
        target = _read_upload(target_up, "target") if target_up is not None and target_up.filename else None
        uploads=request.files.getlist("parts")
        if len(uploads)>11:raise ValueError("Choose up to 12 parts photos per scan")
        additional=[_read_upload(view,"parts") for view in uploads if view.filename]
    except OverflowError as exc:
        return _error(str(exc), 413)
    except ValueError as exc:
        return _error(str(exc), 400)

    build = None
    try:
        if request.form.get("build_id") and target is None:
            build = _load_build(request.form["build_id"])
        step = int(request.form["step"]) if request.form.get("step") else None
    except FileNotFoundError as exc:
        return _error(str(exc), 404)
    except (ValueError, KeyError, TypeError) as exc:
        return _error(f"invalid request: {exc}", 400)

    recognizer = current_app.config.get("VISION_RECOGNIZER")
    if recognizer is None:
        recognizer = make_recognizer(scan_timeout=20)
        if not recognizer.api_key:
            return _error(missing_key_message(), 503)

    adapter = get_adapter(request.form.get("domain") or (build.domain if build else None))
    trace: list = []
    try:
        need = None
        target_items = None
        vocabulary = vocabulary_of(build) if build else None
        if target is not None and request.form.get("target_role") == "reference":
            trace.append({"id": "reference-context", "title": "Kept the reference for assembly planning",
                          "detail": "Instruction pages and finished-build photos provide guidance, not a complete bill of materials. The page or booklet is not a required part.", "ms": None})
        elif target is not None:
            t_recs, _ = _run(target[0], target[1], recognizer, None, trace, "target", adapter.hint)
            target_items, _ = to_inventory(t_recs)
            need = target_items
            vocabulary = sorted({i.kind for i in target_items}) or None
            trace.append({"id": "target-list", "title": "Listed the parts in the finished build",
                          "detail": f"{sum(i.count for i in target_items)} parts visible; anything hidden inside can't be seen",
                          "ms": None})
        recs, model = _run(data, ext, recognizer, vocabulary, trace, "pile", adapter.hint, additional=additional)
    except GeminiError as exc:
        return _error(exc.friendly(), 502)
    except (VideoError, ValueError, OSError) as exc:
        return _error(str(exc), 400)

    t0 = time.perf_counter()
    have, notes = to_inventory(recs)
    skipped = sum(1 for r in recs for n in r.notes if "skipped" in n)
    seen = sum(len(r.observations) for r in recs)
    trace.append({"id": "parse", "title": "Read the model's answer",
                  "detail": f"{seen} sightings" + (f", {skipped} unusable ones skipped" if skipped else ""),
                  "ms": None})
    trace.append({"id": "merge", "title": "Combined sightings into a parts list",
                  "detail": f"{sum(i.count for i in have)} parts of {len(have)} kinds"
                            + (f"; ignored {len(notes)} low-confidence guess{'es' if len(notes) != 1 else ''}" if notes else ""),
                  "ms": int((time.perf_counter() - t0) * 1000)})

    comparison = need_source = None
    if need is None and build is not None:
        need, need_source = adapter.need(build, step), "build"
    elif need is not None:
        need_source = "target"
    if need is not None:
        report = compare(need, have)
        comparison = report.to_dict()
        trace.append({"id": "compare", "title": "Compared with what the build needs",
                      "detail": "you have everything" if report.complete
                                else f"missing {sum(l.need - l.have for l in report.missing)} part(s)",
                      "ms": None})
    sightings = [{"frame": f, **o.to_dict()} for f, r in enumerate(recs) for o in r.observations][:300]
    return jsonify({"items": [i.to_dict() for i in have],
                    "hand_present": any(r.hand_present for r in recs),
                    "notes": notes, "comparison": comparison, "need_source": need_source,
                    "model": model, "domain": adapter.domain, "trace": trace, "sightings": sightings,
                    "reference_present": target is not None,
                    "target_items": [i.to_dict() for i in target_items] if target_items is not None else None})


@vision_bp.get("/builds/<build_id>")
def get_build(build_id):
    try:
        return jsonify(_load_build(build_id).to_dict())
    except FileNotFoundError as exc:
        return _error(str(exc), 404)
    except ValueError as exc:
        return _error(str(exc), 400)


def _saved_builds():
    for path in sorted(BUILDS_DIR.glob("*.json")):
        try:
            yield path.stem, BuildSpec.from_dict(json.loads(path.read_text()))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue


@vision_bp.post("/options")
def options():
    images = []
    if request.mimetype == "multipart/form-data":
        import cv2
        import numpy as np
        try:
            payload = json.loads(request.form.get("payload", "{}"))
            extra_parts=request.files.getlist("parts")
            if len(extra_parts)>11:raise ValueError("Choose up to 12 parts photos per scan")
            uploads=[("source",request.files.get("source")),("reference",request.files.get("reference"))]
            if request.files.get("reference"):uploads += [("parts",upload) for upload in extra_parts]
            for field,upload in uploads:
                if not upload or not upload.filename:
                    continue
                if field == "reference" and not images:
                    return _error("A parts photo is required before a reference photo.", 400)
                data, ext = _read_upload(upload, field)
                if ext in VIDEO_EXT:
                    return _error("Use a still photo for photo-guided assembly planning.", 400)
                # OpenCV applies EXIF orientation when decoding color images.
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("the uploaded file is not a decodable image")
                height, width = image.shape[:2]
                scale = min(1.0, 1800 / max(height, width))
                if scale < 1:
                    image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                                       interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise ValueError("the uploaded photo could not be encoded")
                images.append((encoded.tobytes(), "image/jpeg"))
        except OverflowError as exc:
            return _error(str(exc), 413)
        except (ValueError, OSError, cv2.error) as exc:
            return _error(f"Invalid planning photo or payload: {exc}", 400)
    else:
        payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return _error("JSON body with an 'items' list is required", 400)
    try:
        have = [InventoryItem(normalize_kind(i["kind"]), dict(i.get("attributes") or {}), int(i.get("count", 1)),
                              float(i.get("confidence", 1.0))) for i in payload["items"]]
        n = max(1, min(int(payload.get("n", 4)), 6))
    except (KeyError, TypeError, ValueError) as exc:
        return _error(f"invalid items: {exc}", 400)

    constraints = payload.get("constraints", "")
    if payload.get("generate") and (not isinstance(constraints, str) or len(constraints) > 1000):
        return _error("'constraints' must be text of at most 1000 characters", 400)

    adapter = get_adapter(payload.get("domain"))
    library = []
    for build_id, b in _saved_builds():
        if b.domain != adapter.domain:
            continue
        report = compare(adapter.need(b), have)
        missing = sum(l.need - l.have for l in report.missing)
        library.append({"id": build_id, "name": b.name, "parts": len(b.expected_through(len(b.steps))),
                        "missing": missing, "complete": report.complete, "build": b.to_dict()})
    library.sort(key=lambda o: (o["missing"], o["name"]))

    generated, notes = [], []
    if payload.get("generate"):
        recognizer = current_app.config.get("VISION_RECOGNIZER")
        if recognizer is None:
            recognizer = make_recognizer()
            if not recognizer.api_key:
                return _error(missing_key_message(), 503)
        try:
            result = propose_designs(have, recognizer, n=n, adapter=adapter, constraints=constraints.strip(), images=images)
            generated, notes = result.options, result.notes
            if generated and images:
                from .visual_context import save_visual_context
                visual_context = save_visual_context(images)
                for option in generated:
                    option["build"].setdefault("meta", {})["visual_context"] = visual_context
        except GeminiError as exc:
            notes.append(f"Could not ask the model for designs. {exc.friendly()}")
        except ValueError as exc:
            notes.append(f"The model's reply could not be used: {exc}")
    return jsonify({"library": library, "generated": generated, "notes": notes,
                    "domain": adapter.domain, "domains": known_domains()})


@vision_bp.post("/step-check")
def step_check():
    """Judge from one photo whether a step of a build is done. The build is sent in the request
    (generated builds are not saved), as JSON in the 'build' field."""
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return _error("a 'file' photo of your work is required", 400)
    try:
        data, ext = _read_upload(upload, "photo")
        if ext in VIDEO_EXT:
            return _error("send a photo, not a video, for a step check", 400)
        build = BuildSpec.from_dict(json.loads(request.form.get("build") or "null"))
        step = int(request.form.get("step", ""))
    except OverflowError as exc:
        return _error(str(exc), 413)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return _error(f"invalid request: {exc}", 400)
    recognizer = current_app.config.get("VISION_RECOGNIZER")
    if recognizer is None:
        recognizer = make_recognizer()
        if not recognizer.api_key:
            return _error(missing_key_message(), 503)
    try:
        return jsonify(check_step(recognizer, data, MIME[ext], build, step))
    except GeminiError as exc:
        return _error(exc.friendly(), 502)
    except ValueError as exc:
        return _error(str(exc), 400)


@vision_bp.post("/dims")
def dims():
    """Fill in typical shapes and sizes (cm) for parts that have none, for the 3D mode. The person can edit them."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return _error("JSON body with an 'items' list is required", 400)
    try:
        have = [InventoryItem(normalize_kind(i["kind"]), dict(i.get("attributes") or {}), int(i.get("count", 1)),
                              float(i.get("confidence", 1.0))) for i in payload["items"]]
    except (KeyError, TypeError, ValueError) as exc:
        return _error(f"invalid items: {exc}", 400)
    recognizer = current_app.config.get("VISION_RECOGNIZER")
    if recognizer is None:
        recognizer = make_recognizer()
        if not recognizer.api_key:
            return _error(missing_key_message(), 503)
    notes: list = []
    try:
        have, notes = estimate_sizes(have, recognizer)
    except GeminiError as exc:
        notes.append(f"Could not estimate sizes. {exc.friendly()}")
    except ValueError as exc:
        notes.append(f"The size estimate could not be used: {exc}")
    return jsonify({"items": [i.to_dict() for i in have], "notes": notes})
