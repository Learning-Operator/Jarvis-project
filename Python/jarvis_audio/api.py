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
        text, out = speech.ask_audio(_client(), data, mime, request.args.get("context"), _history(sid)[1], conversational=True)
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


@audio_bp.get("/status")
def audio_status():
    from . import tts
    return jsonify({"engine": "kokoro", "voice": tts.VOICE, "speed": tts.SPEED,
                    "ready": tts._pipeline is not None})


@audio_bp.post("/speak")
def synthesize_speech():
    import io
    from flask import send_file
    from .tts import synthesize
    body = request.get_json(silent=True)
    text = body.get("text") if isinstance(body, dict) else None
    if not isinstance(text, str) or not text.strip():
        return _err(ValueError("text is required"), 400)
    if len(text) > 2000:
        return _err(ValueError("Speech text is too long."), 400)
    try:
        data = synthesize(text.strip())
    except (ImportError, RuntimeError, ValueError, OSError):
        current_app.logger.exception("Kokoro speech failed")
        return _err(ValueError("Kokoro speech is unavailable. Check the server log."), 503)
    return send_file(io.BytesIO(data), mimetype="audio/wav", max_age=0)


START_PHRASE = __import__("re").compile(r"^(?:(?:ok|okay|hey|alright|all right|right|um|uh) )*jarvis (?:(?:lets|let us|can we|can you|could we|could you) )?(?:start|begin|get started|start the guide|start guidance)(?: now| please)?$")


def standby_transcript(data,task=False,context=""):
    from jarvis_vision.llm_guidance import make_client
    from jarvis_vision.gemini import extract_text
    import json
    speech.check_audio(data,"audio/wav")
    client=make_client(timeout=12,retries=0)
    if not task:return speech.literal_transcript(client,data)
    if task:
        prompt=("The user woke Jarvis and was asked to describe a physical task. Transcribe the "
            "speech and decide if it is a task request directed to Jarvis, or an answer to its "
            "clarifying question. Ignore incidental conversation between people, television or "
            "echoes. Do not identify speakers by voice. Return JSON only: "
            '{"directed":true or false,"text":"exact words if directed, otherwise empty"}. '
            "Current clarification, if any: "+context[:800])
    else:
        prompt="Transcribe exactly the clearly spoken words. No commentary. If there is no clear speech, return an empty string."
    body=speech.audio_request(data,"audio/wav",prompt,json_mode=task)
    body["generationConfig"]["maxOutputTokens"]=512
    if client.model.startswith("gemini-3") and "flash" in client.model:
        body["generationConfig"]["thinkingConfig"]={"thinkingLevel":"MINIMAL"}
    elif client.model.startswith("gemini-2.5") and "flash" in client.model:
        body["generationConfig"]["thinkingConfig"]={"thinkingBudget":0}
    try:
        text=extract_text(client._post(body)).strip().strip('"')
    except GeminiError as exc:
        if "no text" in str(exc):return ""
        raise
    if task:
        obj=json.loads(text)
        if not isinstance(obj,dict):raise ValueError("Task input could not be understood. Please try again.")
        return str(obj.get("text","")).strip() if obj.get("directed") is True else ""
    return text


def is_start_phrase(text):
    import re
    # Exact command, not a quoted fragment somewhere in unrelated conversation.
    normalized=re.sub(r"[^a-z ]","",text.lower().replace("’","'")).strip()
    return bool(START_PHRASE.fullmatch(" ".join(normalized.split())))


@audio_bp.post("/start-command")
def start_command():
    try:
        text=standby_transcript(request.get_data())
        matched=is_start_phrase(text)
        return jsonify({"start":matched,"text":text if matched else "","ignored":not matched})
    except (ValueError,GeminiError) as exc:
        return _err(exc,502 if isinstance(exc,GeminiError) else 400)


@audio_bp.post("/task-input")
def task_input():
    try:
        text=standby_transcript(request.get_data(),task=True,context=request.args.get("context",""))
        return jsonify({"text":text,"ignored":not bool(text)})
    except (ValueError,GeminiError) as exc:
        return _err(exc,502 if isinstance(exc,GeminiError) else 400)
