"""OpenAI (or any server that speaks its chat API) as the main model, in place of Gemini.

The same two calls the Gemini client offers, so the loop's advisor and step judge work with either:

    client.complete(prompt, temperature) -> JSON text          # advice
    client.ask_about_image(image, mime, prompt) -> JSON text   # is this step done?

Standard library only. Settings (environment or .env):

    OPENAI_API_KEY     required
    OPENAI_MODEL       default gpt-4o-mini; must be a model that accepts images
    OPENAI_BASE_URL    default https://api.openai.com/v1 (OpenRouter and similar also work)

Chosen by ``jarvis_loop.providers.make_client`` when JARVIS_MAIN_PROVIDER=openai, or when there is an
OpenAI key and no Gemini key.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_BASE_URL = "https://api.openai.com/v1"

Transport = Callable[[str, Dict[str, str], Dict[str, Any]], Dict[str, Any]]


class OpenAIError(RuntimeError):
    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def retryable(self) -> bool:
        return self.status in (429, 500, 502, 503, 504)


def _http_post(url: str, headers: Dict[str, str], body: Dict[str, Any], timeout: float = 30.0) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        try:
            detail = json.loads(detail)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            detail = detail[:300]
        raise OpenAIError(f"OpenAI returned HTTP {exc.code}: {detail}", exc.code) from None
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise OpenAIError(f"could not reach OpenAI: {exc}") from None


class OpenAIClient:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 base_url: Optional[str] = None, timeout: float = 30.0, retries: int = 1,
                 backoff: float = 1.0, transport: Optional[Transport] = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.retries, self.backoff, self._sleep = retries, backoff, sleep
        self._transport = transport or (lambda url, headers, body: _http_post(url, headers, body, timeout))
        self.last_usage: Dict[str, int] = {}    # tokens of the last call

    def _chat(self, content: Any) -> str:
        if not self.api_key:
            raise OpenAIError("no API key: set OPENAI_API_KEY")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        # No temperature: newer models accept only their default, and the prompts ask for short, plain answers.
        body = {"model": self.model, "messages": [{"role": "user", "content": content}],
                "response_format": {"type": "json_object"}}
        for attempt in range(self.retries + 1):
            try:
                reply = self._transport(f"{self.base_url}/chat/completions", headers, body)
                break
            except OpenAIError as exc:
                if not exc.retryable or attempt == self.retries:
                    raise
                self._sleep(self.backoff * (2 ** attempt))
        usage = reply.get("usage") if isinstance(reply, dict) else None
        if isinstance(usage, dict):
            self.last_usage = {"input_tokens": int(usage.get("prompt_tokens") or 0),
                               "output_tokens": int(usage.get("completion_tokens") or 0)}
        try:
            text = reply["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise OpenAIError("OpenAI's reply did not have the expected shape") from None
        if not isinstance(text, str) or not text.strip():
            raise OpenAIError("OpenAI's answer had no text")
        return text

    def complete(self, prompt: str, temperature: float = 0.8) -> str:
        """Text in, JSON text out. ``temperature`` is accepted for compatibility and not sent."""
        return self._chat(prompt)

    def ask_about_image(self, image: bytes, mime: str, prompt: str) -> str:
        """A question about one photo; JSON text back."""
        data = base64.b64encode(image).decode("ascii")
        parts: List[Dict[str, Any]] = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
        ]
        return self._chat(parts)

    def ask_about_images(self, images, prompt):
        parts = [{"type": "text", "text": prompt}]
        for image, mime in images:
            data = base64.b64encode(image).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        return self._chat(parts)
