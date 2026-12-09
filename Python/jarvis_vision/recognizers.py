"""Which model looks at photos to name the parts (and answers the other vision questions).

    JARVIS_RECOGNIZER=gemini   (default) Gemini, GEMINI_API_KEY
    JARVIS_RECOGNIZER=ollama   a local vision model through Ollama (JARVIS_VISION_MODEL, default
                               qwen2.5vl:7b; OLLAMA_HOST); no key, no per-call cost
    JARVIS_RECOGNIZER=openai   OpenAI (OPENAI_MODEL, default gpt-4o-mini), OPENAI_API_KEY

The Ollama and OpenAI clients live in ``jarvis_loop`` and are imported only when chosen, so this
package still needs nothing beyond the standard library by default. Whatever the provider, the
recognizer has the Gemini recognizer's calls (``recognize``, ``complete``, ``ask_about_image``,
``api_key``, ``stats``, ``model``) and raises ``GeminiError`` on failure, so callers and the
HTTP routes need no change.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional, Sequence

from .gemini import GeminiError, GeminiRecognizer, build_prompt
from .perception import Recognition, parse_recognition

RECOGNIZERS = ("gemini", "ollama", "openai")


def recognizer_provider() -> str:
    chosen = (os.environ.get("JARVIS_RECOGNIZER") or "gemini").strip().lower()
    if chosen not in RECOGNIZERS:
        raise RuntimeError(f"unknown JARVIS_RECOGNIZER {chosen!r}; use {', '.join(RECOGNIZERS)}")
    return chosen


class ClientRecognizer:
    """Part recognition through any client with ``ask_about_image`` and ``complete`` (Ollama, OpenAI).
    Uses the same prompt and parser as the Gemini recognizer, so results are comparable."""

    def __init__(self, client: Any, provider: str) -> None:
        self.client = client
        self.provider = provider
        self.model = f"{provider}:{getattr(client, 'model', '?')}"
        self.api_key = getattr(client, "api_key", None)
        self.stats: Dict[str, Any] = {"calls": 0, "retries": 0, "model": self.model, "fallback_used": False}
        self.last_ms: Optional[float] = None
        self.last_usage: Dict[str, int] = {}

    def _call(self, fn: Any, *args: Any, **kwargs: Any) -> str:
        self.stats["calls"] += 1
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        except GeminiError:
            raise
        except RuntimeError as exc:     # OllamaError, OpenAIError
            raise GeminiError(f"{self.model}: {exc}", getattr(exc, "status", None)) from None
        finally:
            self.last_ms = round((time.perf_counter() - t0) * 1000, 1)
            self.last_usage = dict(getattr(self.client, "last_usage", None) or {})

    def complete(self, prompt: str, temperature: float = 0.8, **_ignored: Any) -> str:
        return self._call(self.client.complete, prompt, temperature)

    def complete_with_images(self, prompt, images, temperature=0.3, *, system_instruction=None):
        if system_instruction:
            prompt = system_instruction + "\n\n" + prompt
        return self._call(self.client.ask_about_images, images, prompt)

    def ask_about_image(self, image: bytes, mime: str, prompt: str) -> str:
        return self._call(self.client.ask_about_image, image, mime, prompt)

    def recognize(self, image: bytes, mime: str = "image/jpeg",
                  vocabulary: Optional[Sequence[str]] = None, hint: Optional[str] = None) -> Recognition:
        text = self.ask_about_image(image, mime, build_prompt(vocabulary, hint))
        try:
            return parse_recognition(text)
        except ValueError as exc:
            raise GeminiError(f"{self.model}: {exc}") from None


def make_recognizer(provider: Optional[str] = None, *, scan_timeout: Optional[float] = None) -> Any:
    """The configured recognizer. Its ``api_key`` is empty when the provider needs a key and has none."""
    provider = provider or recognizer_provider()
    if provider == "ollama":
        from jarvis_loop.ollama import OllamaClient

        return ClientRecognizer(OllamaClient(), "ollama")
    if provider == "openai":
        from jarvis_loop.openai_client import OpenAIClient

        return ClientRecognizer(OpenAIClient(timeout=scan_timeout or 30.0), "openai")
    return GeminiRecognizer(scan_timeout=scan_timeout)


def missing_key_message(provider: Optional[str] = None) -> str:
    provider = provider or recognizer_provider()
    return {"openai": "OPENAI_API_KEY is not set on the server"}.get(provider, "GEMINI_API_KEY is not set on the server")


__all__ = ["ClientRecognizer", "make_recognizer", "recognizer_provider", "missing_key_message", "RECOGNIZERS"]
