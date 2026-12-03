"""Speech in (transcribe) and answer out (short spoken reply), both through Gemini.

Audio goes in as inline base64 (WAV, under ~20 MB). NOT YET RUN AGAINST THE REAL API: the request
follows the documented generateContent audio shape; if the first call fails, GeminiError carries the
server's message. Fix the request here, nowhere else.
"""
from __future__ import annotations

import base64
import re
import struct
from typing import Any, Dict, Optional

from jarvis_vision.gemini import GeminiError, GeminiRecognizer, extract_text
from . import spoken

MAX_AUDIO_BYTES = 18 * 1024 * 1024
ALLOWED_MIME = {"audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/aac",
                "audio/ogg", "audio/flac", "audio/aiff"}

TRANSCRIBE_PROMPT = ("Transcribe this speech exactly. Reply with only the words spoken, no quotes, "
                     "no commentary. If there is no clear speech, reply with an empty string.")


def check_audio(data: bytes, mime: str) -> None:
    if not data:
        raise ValueError("no audio received")
    if len(data) > MAX_AUDIO_BYTES:
        raise ValueError("audio is too long; keep each question under about a minute")
    if mime.split(";")[0].strip().lower() not in ALLOWED_MIME:
        raise ValueError(f"unsupported audio type {mime!r}; send WAV")


def wav_seconds(data: bytes) -> Optional[float]:
    """Length of a plain PCM WAV, or None if the header is not one."""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    try:
        byte_rate = struct.unpack_from("<I", data, 28)[0]
        return (len(data) - 44) / byte_rate if byte_rate else None
    except struct.error:
        return None


def audio_request(data: bytes, mime: str, prompt: str, json_mode: bool = False) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {"temperature": 0}
    if json_mode:
        cfg["responseMimeType"] = "application/json"
    return {"contents": [{"role": "user", "parts": [
        {"text": prompt},
        {"inline_data": {"mime_type": mime.split(";")[0].strip(),
                         "data": base64.b64encode(data).decode("ascii")}}]}],
        "generationConfig": cfg}


def transcribe(client: GeminiRecognizer, data: bytes, mime: str = "audio/wav") -> str:
    check_audio(data, mime)
    try:
        text = extract_text(client._post(audio_request(data, mime, TRANSCRIBE_PROMPT)))
    except GeminiError as exc:
        # An empty/silent clip comes back with no text; that is "heard nothing", not a failure.
        if "no text" in str(exc):
            return ""
        raise
    return text.strip().strip('"').strip()


REPLY_RULES = (
    "You are Jarvis, a hands-on build assistant speaking out loud to someone mid-task. "
    "Answer in ONE short spoken sentence (under 14 words) unless they ask for detail. "
    "No lists, no markdown, no preamble like 'Sure' or 'Great question'. "
    "If you are unsure, say so briefly and say what to check. Use only the scene facts given; "
    "never invent parts or steps.")


def build_reply_prompt(question: str, context: Optional[str], detail: bool = False, history=None) -> str:
    rules = REPLY_RULES + (" The user asked for detail: use up to three short sentences." if detail else "")
    parts = [rules]
    if context:
        parts.append("What is known right now:\n" + context.strip()[:2000])
    if history:
        turns = "\n".join(f"{'They' if t['role'] == 'user' else 'You'}: {t['text']}" for t in history[-8:])
        parts.append("Conversation so far:\n" + turns)
    parts.append("They said: " + question.strip())
    return "\n\n".join(parts)


_DETAIL = re.compile(r"\b(explain|in detail|more detail|why|walk me through|tell me more)\b", re.I)


def reply(client: GeminiRecognizer, question: str, context: Optional[str] = None, history=None) -> str:
    q = (question or "").strip()
    if not q:
        return ""
    detail = bool(_DETAIL.search(q))
    body = {"contents": [{"role": "user", "parts": [{"text": build_reply_prompt(q, context, detail, history)}]}],
            "generationConfig": {"temperature": 0.3}}
    text = extract_text(client._post(body))
    return spoken.shorten(text, max_words=40 if detail else spoken.MAX_WORDS)


ASK_RULES = ("The audio is the user speaking to you. First transcribe it exactly, then answer as described. "
             'Reply with JSON only: {"heard": "<their exact words, empty if no clear speech>", "reply": "<your spoken answer>"}. '
             "If there was no clear speech, both fields are empty strings.")


def ask_audio(client: GeminiRecognizer, data: bytes, mime: str = "audio/wav",
              context: Optional[str] = None, history=None):
    """One model call for the whole turn: transcript and short spoken reply. Returns (heard, reply)."""
    import json
    check_audio(data, mime)
    prompt = ASK_RULES + "\n\n" + build_reply_prompt("(see the audio)", context, False, history)
    try:
        raw = extract_text(client._post(audio_request(data, mime, prompt, json_mode=True)))
    except GeminiError as exc:
        if "no text" in str(exc):
            return "", ""
        raise
    try:
        obj = json.loads(raw)
    except ValueError:
        raise GeminiError("Gemini's answer was not valid JSON") from None
    heard = str(obj.get("heard") or "").strip()
    out = spoken.shorten(str(obj.get("reply") or ""), max_words=40 if _DETAIL.search(heard) else spoken.MAX_WORDS)
    return heard, (out if heard else "")
