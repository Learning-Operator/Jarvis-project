"""A local vision model (Qwen-VL through Ollama) as the plan step judge.

    judge = OllamaStepJudge()                     # JARVIS_VISION_MODEL, default qwen2.5vl:7b
    verdict = judge.judge(frame, plan, step)      # same answer shape as plan.GeminiStepJudge
    verdict = judge.judge(crop, plan, step, crop=True)   # the hole-labelled crop of what changed

Settings (environment or .env):

    JARVIS_VISION_MODEL   the Ollama model tag (default qwen2.5vl:7b; check it with `ollama list`)
    OLLAMA_HOST           default http://localhost:11434

One POST to /api/chat, not streamed: the image as base64 in ``images``, ``format`` set to the
answer's JSON schema (so the reply is always parseable), ``think: false``, temperature 0, a small
``num_predict`` and ``keep_alive`` 30m so the model stays loaded on the GPU between looks.
Standard library only. ``last_usage`` holds the token counts Ollama reports for the last call.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional

from .plan import encode_frame, judge_prompt, parse_judgement

DEFAULT_MODEL = "qwen2.5vl:7b"
DEFAULT_HOST = "http://localhost:11434"

JUDGE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "state": {"type": "string", "enum": ["done", "mistake", "in_progress", "unclear"]},
        "confidence": {"type": "number"},
        "seen": {"type": "string"},
        "problem": {"type": ["string", "null"]},
        "fix": {"type": ["string", "null"]},
    },
    "required": ["state", "confidence", "seen", "problem", "fix"],
}

Transport = Callable[[str, Dict[str, Any]], Dict[str, Any]]


class OllamaError(RuntimeError):
    pass


def _host() -> str:
    host = (os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).strip().rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    if host.count(":") == 1:          # "http://myhost" -> default port
        host += ":11434"
    return host.replace("://0.0.0.0", "://localhost")


def _http_post(url: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        raise OllamaError(f"could not reach Ollama at {url} (is `ollama serve` running?): {exc}") from None


class OllamaStepJudge:
    def __init__(self, model: Optional[str] = None, host: Optional[str] = None, timeout: float = 60.0,
                 num_predict: int = 200, keep_alive: str = "30m", use_crop: bool = False,
                 transport: Optional[Transport] = None) -> None:
        self.model = model or os.environ.get("JARVIS_VISION_MODEL") or DEFAULT_MODEL
        self.host = (host or _host()).rstrip("/")
        self.num_predict = num_predict
        self.keep_alive = keep_alive
        self.use_crop = use_crop
        self.name = f"ollama:{self.model}"
        self.last_usage: Dict[str, int] = {}
        self._transport = transport or (lambda url, body: _http_post(url, body, timeout))

    def request(self, image: bytes, prompt: str) -> Dict[str, Any]:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(image).decode("ascii")]}],
            "stream": False,
            "format": JUDGE_SCHEMA,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0, "num_predict": self.num_predict},
        }

    def judge(self, frame: Any, plan: Any, step: int, crop: Any = False) -> Dict[str, Any]:
        image, _mime = encode_frame(frame)
        reply = self._transport(f"{self.host}/api/chat", self.request(image, judge_prompt(plan, step, crop)))
        try:
            text = reply["message"]["content"]
        except (KeyError, TypeError):
            raise OllamaError(f"Ollama's reply did not have the expected shape: {str(reply)[:200]}") from None
        self.last_usage = {"input_tokens": int(reply.get("prompt_eval_count") or 0),
                           "output_tokens": int(reply.get("eval_count") or 0)}
        return parse_judgement(text)

    def judge_sequence(self, previous, frame, plan, step):
        before, _ = encode_frame(previous)
        image, _ = encode_frame(frame)
        prompt = judge_prompt(plan, step) + "\nTwo chronological images follow: earlier, then current. Judge the current state and describe what changed."
        body = self.request(image, prompt)
        body["messages"][0]["images"].insert(0, base64.b64encode(before).decode("ascii"))
        reply = self._transport(f"{self.host}/api/chat", body)
        try:
            text = reply["message"]["content"]
        except (KeyError, TypeError):
            raise OllamaError("Ollama did not return a usable visual check") from None
        self.last_usage = {"input_tokens": int(reply.get("prompt_eval_count") or 0),
                           "output_tokens": int(reply.get("eval_count") or 0)}
        return parse_judgement(text)


class OllamaClient:
    """The local vision model with the same two calls as the Gemini and OpenAI clients, so it can
    stand in for them outside the step judge (recognizing parts, sizes, designs):

        client.complete(prompt, temperature) -> JSON text
        client.ask_about_image(image, mime, prompt) -> JSON text

    Replies are forced to JSON (``format: "json"``); ``last_usage`` holds the last call's tokens.
    """

    def __init__(self, model: Optional[str] = None, host: Optional[str] = None, timeout: float = 120.0,
                 num_predict: int = 2048, keep_alive: str = "30m",
                 transport: Optional[Transport] = None) -> None:
        self.model = model or os.environ.get("JARVIS_VISION_MODEL") or DEFAULT_MODEL
        self.host = (host or _host()).rstrip("/")
        self.num_predict = num_predict
        self.keep_alive = keep_alive
        self.api_key = "local"           # no key needed; callers check this attribute
        self.last_usage: Dict[str, int] = {}
        self._transport = transport or (lambda url, body: _http_post(url, body, timeout))

    def _chat(self, message: Dict[str, Any], temperature: float) -> str:
        body = {"model": self.model, "messages": [message], "stream": False, "format": "json",
                "think": False, "keep_alive": self.keep_alive,
                "options": {"temperature": temperature, "num_predict": self.num_predict}}
        reply = self._transport(f"{self.host}/api/chat", body)
        try:
            text = reply["message"]["content"]
        except (KeyError, TypeError):
            raise OllamaError(f"Ollama's reply did not have the expected shape: {str(reply)[:200]}") from None
        self.last_usage = {"input_tokens": int(reply.get("prompt_eval_count") or 0),
                           "output_tokens": int(reply.get("eval_count") or 0)}
        if not isinstance(text, str) or not text.strip():
            raise OllamaError("Ollama's answer had no text")
        return text

    def complete(self, prompt: str, temperature: float = 0.8) -> str:
        return self._chat({"role": "user", "content": prompt}, temperature)

    def ask_about_image(self, image: bytes, mime: str, prompt: str) -> str:
        return self._chat({"role": "user", "content": prompt,
                           "images": [base64.b64encode(image).decode("ascii")]}, 0.0)


    def ask_about_images(self, images, prompt):
        return self._chat({"role": "user", "content": prompt,
                           "images": [base64.b64encode(image).decode("ascii") for image, _ in images]}, 0.0)


__all__ = ["OllamaStepJudge", "OllamaClient", "OllamaError", "JUDGE_SCHEMA", "DEFAULT_MODEL"]
