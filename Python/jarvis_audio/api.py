"""HTTP endpoints for voice. Register with ``app.register_blueprint(audio_bp)``.

POST /api/audio/transcribe   body: raw WAV (Content-Type audio/wav)  -> {"text": "..."}
POST /api/audio/ask          body: raw WAV, ?sid=...&context=...      -> {"text","reply"}  (one model call)
POST /api/audio/reply        json {"question","context"}              -> {"reply"}
POST /api/audio/correction   json {"fix"} or {"move":{...}}           -> {"say"}
"""
from __future__ import annotations

from typing import Optional

from flask import Blueprint, current_app, jsonify, request

from jarvis_vision.gemini import GeminiError, GeminiRecognizer
from . import speech, spoken

audio_bp = Blueprint("audio", __name__, url_prefix="/api/audio")
_MAX_SESSIONS, _MAX_TURNS = 50, 12


def _history(sid):
    store = current_app.config.setdefault("AUDIO_SESSIONS", {})
    if not sid:
        return None, []
    if sid not in store and len(store) >= _MAX_SESSIONS:
        store.pop(next(iter(store)))                      # forget the oldest conversation
    return store, store.setdefault(sid, [])


def _remember(sid, said, replied):
    store, h = _history(sid)
    if store is not None and replied:
        h += [{"role": "user", "text": said}, {"role": "model", "text": replied}]
        del h[:-_MAX_TURNS]


def _client() -> GeminiRecognizer:
    c = current_app.config.get("AUDIO_CLIENT")           # tests inject a fake-transport client
    return c or GeminiRecognizer()


def _err(exc: Exception, code: int):
    msg = exc.friendly() if isinstance(exc, GeminiError) else str(exc)
    return jsonify({"error": msg}), code


def _wav_in():
    data, mime = request.get_data(), request.mimetype or "audio/wav"
    speech.check_audio(data, mime)
    return data, mime


@audio_bp.post("/transcribe")
def transcribe():
    try:
        data, mime = _wav_in()
        return jsonify({"text": speech.transcribe(_client(), data, mime)})
    except ValueError as exc:
        return _err(exc, 400)
    except GeminiError as exc:
        return _err(exc, 502)


@audio_bp.post("/ask")
def ask():
    try:
        data, mime = _wav_in()
        sid = request.args.get("sid")
        text, out = speech.ask_audio(_client(), data, mime, request.args.get("context"), _history(sid)[1])
        _remember(sid, text, out)
        return jsonify({"text": text, "reply": out})
    except ValueError as exc:
        return _err(exc, 400)
    except GeminiError as exc:
        return _err(exc, 502)


@audio_bp.post("/reply")
def reply():
    body = request.get_json(silent=True) or {}
    q = (body.get("question") or "").strip()
    if not q:
        return _err(ValueError("question is required"), 400)
    try:
        sid = body.get("sid")
        out = speech.reply(_client(), q, body.get("context"), _history(sid)[1])
        _remember(sid, q, out)
        return jsonify({"reply": out})
    except GeminiError as exc:
        return _err(exc, 502)


@audio_bp.post("/correction")
def correction():
    body = request.get_json(silent=True) or {}
    try:
        m = body.get("move")
        if m:
            say = spoken.move(m["thing"], m["direction"], int(m.get("amount", 1)), m.get("unit", "hole"))
        else:
            say = spoken.from_fix(body.get("fix"))
    except (KeyError, ValueError, TypeError) as exc:
        return _err(ValueError(f"bad correction: {exc}"), 400)
    return jsonify({"say": say})
