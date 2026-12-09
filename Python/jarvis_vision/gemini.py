"""Ask Gemini what is in an image.

Uses the standard ``generateContent`` REST call with the image sent inline.
No SDK needed (standard library only). Set GEMINI_API_KEY in the environment
(or a .env file the CLI/server loads).

NOT YET RUN AGAINST THE REAL API: the request follows the documented generateContent
shape, but this was written without an API key. If the first real call fails,
GeminiError carries the server's own message; fix the request here, nowhere else.
"""
from __future__ import annotations

import base64
import json
import os
import ssl
import certifi
import time
import urllib.error
import urllib.request
from functools import partial
from typing import Any, Callable, Dict, Optional, Sequence

from .perception import Recognition, parse_recognition

DEFAULT_MODEL = "gemini-3.8-flash"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

Transport = Callable[[str, Dict[str, str], Dict[str, Any]], Dict[str, Any]]


class GeminiError(RuntimeError):
    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status  # HTTP status when the server answered

    @property
    def retryable(self) -> bool:
        """Overloaded / rate limited / server hiccup: worth trying again."""
        return self.status in (429, 500, 502, 503, 504)

    @property
    def quota_exhausted(self) -> bool:
        """A per-day quota is spent: retrying the same model cannot help until it resets."""
        text = str(self).lower()
        return self.status == 429 and ("perday" in text or "per day" in text or "requests per day" in text)

    def friendly(self) -> str:
        """One plain sentence for the screen instead of the raw HTTP reply."""
        text = str(self).lower()
        if "perday" in text or "per day" in text:
            return ("Gemini's daily limit for this key is used up. It resets around midnight Pacific. "
                    "You can also turn on billing, or set GEMINI_MODEL to a model you have not used today.")
        if self.status == 402:
            return "Gemini credits are depleted. Transcription can still work, but this model cannot generate a response."
        if self.status == 503 or "high demand" in text or "overloaded" in text:
            return "Gemini is overloaded right now. Try again in a minute."
        if self.status == 429:
            return "Gemini is rate limiting this key. Wait a minute and try again."
        msg = str(self)
        return msg if len(msg) <= 300 else msg[:297] + "..."


class GeminiTimeout(GeminiError):
    def friendly(self) -> str:
        return "Gemini did not respond in time. Try scanning again."


def build_prompt(vocabulary: Optional[Sequence[str]] = None, hint: Optional[str] = None) -> str:
    lines = [
        "You are the eyes of a build-assistant. Look at the image and list every distinct",
        "physical part or component you can see, ONE entry per individual object.",
        "Do not guess at parts that are hidden or out of frame, and do not merge several",
        "objects into one entry.",
        "",
        "Reply with JSON only, in exactly this shape:",
        '{"hand_present": false,',
        ' "items": [{"kind": "...", "attributes": {"color": "..."},',
        '            "confidence": 0.0, "box": [ymin, xmin, ymax, xmax]}]}',
        "- kind: a short lowercase name with underscores (for example brick_2x4, screw, resistor).",
        "- attributes: anything else that tells two parts of the same kind apart (color, value).",
        "- confidence: your honest probability from 0 to 1 that kind and attributes are right.",
        "- box: integers 0 to 1000, normalized to the image, as [ymin, xmin, ymax, xmax].",
        "- hand_present: true if a human hand is touching or covering the parts.",
    ]
    if hint is None:                       # callers that name no domain get the original LEGO behaviour
        from .adapters import LEGO
        hint = LEGO.hint
    if hint:
        lines += ["", hint]
    if vocabulary:
        lines += ["", "Use these exact kind names whenever a part matches one of them:",
                  ", ".join(vocabulary) + ".",
                  "If something fits none of them, still list it under your own short name."]
    return "\n".join(lines)


def build_request(image: bytes, mime: str, prompt: str) -> Dict[str, Any]:
    return {
        "contents": [{"role": "user", "parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": mime, "data": base64.b64encode(image).decode("ascii")}},
        ]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }


def _http_post(url: str, headers: Dict[str, str], body: Dict[str, Any], timeout: float = 90.0) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl.create_default_context(cafile=certifi.where())) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        raise GeminiError(f"Gemini returned HTTP {exc.code}: {detail}", exc.code) from None
    except TimeoutError:
        raise GeminiTimeout(f"Gemini request timed out after {timeout:g} seconds") from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise GeminiTimeout(f"Gemini request timed out after {timeout:g} seconds") from None
        raise GeminiError(f"could not reach Gemini: {exc}") from None


def extract_text(response: Dict[str, Any]) -> str:
    cands = response.get("candidates") or []
    if not cands:
        block = (response.get("promptFeedback") or {}).get("blockReason")
        raise GeminiError(f"Gemini returned no answer" + (f" (blocked: {block})" if block else ""))
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    if not text.strip():
        raise GeminiError(f"Gemini's answer had no text (finish reason: {cands[0].get('finishReason')})")
    return text


class GeminiRecognizer:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 transport: Optional[Transport] = None, retries: int = 4,
                 backoff: float = 2.0, sleep: Callable[[float], None] = time.sleep,
                 fallback_model: Optional[str] = None, *, scan_timeout: Optional[float] = None) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
        # Optional second model to try if the first stays overloaded (set GEMINI_FALLBACK_MODEL).
        self.fallback_model = fallback_model or os.environ.get("GEMINI_FALLBACK_MODEL")
        self._transport = transport or _http_post
        self.scan_timeout = scan_timeout
        self.retries, self.backoff, self._sleep = retries, backoff, sleep
        # What happened during the most recent work, for showing the process to the user.
        self.stats: Dict[str, Any] = {"calls": 0, "retries": 0, "model": None, "fallback_used": False}

    def _call(self, model: str, headers: Dict[str, str], body: Dict[str, Any], *,
              scan: bool = False) -> Dict[str, Any]:
        """Call one model, retrying temporary failures with growing pauses (2s, 4s, 8s...)."""
        retries = self.retries
        transport = self._transport
        if scan:
            if model.startswith("gemini-3.") and "-flash" in model and "-image" not in model:
                body = {**body, "generationConfig": {**body["generationConfig"],
                                                    "thinkingConfig": {"thinkingLevel": "LOW"}}}
            if self.scan_timeout is not None:
                retries = 0
                if transport is _http_post:
                    transport = partial(_http_post, timeout=self.scan_timeout)
        for attempt in range(retries + 1):
            self.stats["calls"] += 1
            try:
                reply = transport(ENDPOINT.format(model=model), headers, body)
                self.stats["model"] = model
                return reply
            except GeminiError as exc:
                if not exc.retryable or exc.quota_exhausted or attempt == retries:
                    raise
                self.stats["retries"] += 1
                self._sleep(self.backoff * (2 ** attempt))
        raise GeminiError("unreachable")  # pragma: no cover

    def _post(self, body: Dict[str, Any], *, scan: bool = False) -> Dict[str, Any]:
        """Send one request: retries, then the optional backup model."""
        if not self.api_key and self._transport is _http_post:
            raise GeminiError("no API key: set GEMINI_API_KEY")
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key or ""}
        try:
            return self._call(self.model, headers, body, scan=scan)
        except GeminiError as exc:
            timed_out = scan and self.scan_timeout is not None and isinstance(exc, GeminiTimeout)
            if not self.fallback_model or self.fallback_model == self.model or not (exc.retryable or timed_out):
                raise
            try:
                reply = self._call(self.fallback_model, headers, body, scan=scan)
                self.stats["fallback_used"] = True
                return reply
            except GeminiError as exc2:
                if timed_out and isinstance(exc2, GeminiTimeout):
                    raise GeminiTimeout("Both Gemini models timed out") from None
                raise GeminiError(f"{exc} | backup model {self.fallback_model} also failed: {exc2}",
                                  exc.status) from None

    def complete(self, prompt: str, temperature: float = 0.8, *, system_instruction: Optional[str] = None) -> str:
        """Text in, JSON text out (no image). Used to ask the model to design things."""
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"}}
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        return extract_text(self._post(body))

    def complete_with_images(self, prompt, images, temperature=0.3, *, system_instruction=None, generation_config=None):
        parts = [{"text": prompt}]
        for image, mime in images:
            parts.append({"inline_data": {"mime_type": mime,
                         "data": base64.b64encode(image).decode("ascii")}})
        body = {"contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"}}
        if generation_config:
            body["generationConfig"].update(generation_config)
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        return extract_text(self._post(body))

    def ask_about_image(self, image: bytes, mime: str, prompt: str) -> str:
        """A free-form question about one photo; JSON text back (used by the step check)."""
        return extract_text(self._post(build_request(image, mime, prompt)))

    def recognize(self, image: bytes, mime: str = "image/jpeg",
                  vocabulary: Optional[Sequence[str]] = None, hint: Optional[str] = None) -> Recognition:
        if not self.api_key and self._transport is _http_post:
            raise GeminiError("no API key: set GEMINI_API_KEY")
        body = build_request(image, mime, build_prompt(vocabulary, hint))
        reply = self._post(body, scan=True)
        try:
            return parse_recognition(extract_text(reply))
        except ValueError as exc:
            raise GeminiError(str(exc)) from None
