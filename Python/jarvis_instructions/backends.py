"""LLM backends. A backend is anything with ``name`` and ``complete(messages, schema) -> str``.

OpenAICompatBackend talks to any server that speaks the OpenAI chat API, which
includes Ollama (http://localhost:11434/v1), LM Studio, llama.cpp's server, vLLM,
and hosted services such as OpenRouter. Switching models or hosts is configuration,
not code:

    JARVIS_LLM_BASE_URL   default http://localhost:11434/v1  (Ollama)
    JARVIS_LLM_MODEL      default qwen3.5:9b
    JARVIS_LLM_API_KEY    default empty (local servers do not need one)

ScriptedBackend replays canned replies. It is for tests and for working on the
rest of the pipeline before an LLM server is set up.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Sequence

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen3.5:9b"


class BackendError(RuntimeError):
    """The LLM server could not be reached or answered badly."""


class OpenAICompatBackend:
    def __init__(self, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout: float = 120.0, temperature: float = 0.2):
        self.base_url = (base_url or os.environ.get("JARVIS_LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.environ.get("JARVIS_LLM_MODEL") or DEFAULT_MODEL
        self.api_key = api_key or os.environ.get("JARVIS_LLM_API_KEY") or ""
        self.timeout = timeout
        self.temperature = temperature

    @property
    def name(self) -> str:
        return self.model

    def complete(self, messages: List[Dict[str, str]], schema: Dict[str, Any]) -> str:
        import requests  # imported here so the rest of the package needs no dependencies

        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            # Asks the server to constrain output to the schema. Servers that ignore this
            # still work: the generator validates every reply and retries.
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "task_instructions", "schema": schema}},
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            resp = requests.post(f"{self.base_url}/chat/completions", json=body,
                                 headers=headers, timeout=self.timeout)
        except requests.RequestException as exc:
            raise BackendError(f"could not reach the LLM server at {self.base_url}: {exc}") from exc
        if resp.status_code != 200:
            raise BackendError(f"LLM server returned HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            return resp.json()["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, ValueError, TypeError):
            raise BackendError("LLM server reply did not have the expected shape") from None


class ScriptedBackend:
    """Returns the given replies in order, repeating the last one forever."""

    def __init__(self, replies: Sequence[str], name: str = "scripted"):
        if not replies:
            raise ValueError("need at least one reply")
        self.replies = list(replies)
        self.name = name
        self.calls: List[List[Dict[str, str]]] = []

    def complete(self, messages: List[Dict[str, str]], schema: Dict[str, Any]) -> str:
        self.calls.append(messages)
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
