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

    def judge(self, frame: Any, plan: Any, step: int, crop: bool = False) -> Dict[str, Any]:
        image, _mime = encode_frame(frame)
        reply = self._transport(f"{self.host}/api/chat", self.request(image, judge_prompt(plan, step, crop)))
        try:
            text = reply["message"]["content"]
        except (KeyError, TypeError):
            raise OllamaError(f"Ollama's reply did not have the expected shape: {str(reply)[:200]}") from None
        self.last_usage = {"input_tokens": int(reply.get("prompt_eval_count") or 0),
                           "output_tokens": int(reply.get("eval_count") or 0)}
        return parse_judgement(text)


__all__ = ["OllamaStepJudge", "OllamaError", "JUDGE_SCHEMA", "DEFAULT_MODEL"]
