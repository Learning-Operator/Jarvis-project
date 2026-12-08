"""LLM backends. A backend is anything with ``name`` and ``complete(messages, schema) -> str``.

Two real backends, chosen by ``make_backend`` (and therefore by configuration, not code):

* OllamaBackend (default). Talks to Ollama's native /api/chat. This is the path that
  can switch a reasoning model's "thinking" off (much faster for JSON generation) and
  that constrains output to the schema.
* OpenAICompatBackend. Any server speaking the OpenAI chat API: LM Studio, llama.cpp's
  server, vLLM, or a hosted service such as OpenRouter.

Settings (environment variables, also read from a .env file by the CLI and server):

    JARVIS_LLM_BACKEND    "ollama" (default) or "openai"
    JARVIS_LLM_MODEL      default qwen3.5:9b
    JARVIS_LLM_BASE_URL   default http://localhost:11434 (ollama) / http://localhost:11434/v1 (openai)
    JARVIS_LLM_API_KEY    only for hosted openai-style services
    JARVIS_LLM_TIMEOUT    seconds to wait for one reply, default 300
    JARVIS_LLM_NUM_CTX    Ollama context window in tokens, default 8192

ScriptedBackend replays canned replies. It is for tests and for working on the rest of
the pipeline before an LLM server is set up.
"""
from __future__ import annotations

import os
import json
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_MODEL = "qwen3.5:9b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OPENAI_URL = "http://localhost:11434/v1"
DEFAULT_TIMEOUT = 300.0
DEFAULT_NUM_CTX = 8192
# Kept for older imports.
DEFAULT_BASE_URL = DEFAULT_OPENAI_URL


class BackendError(RuntimeError):
    """The LLM server could not be reached or answered badly."""


def _timeout(value: Optional[float]) -> float:
    if value is not None:
        return float(value)
    raw = os.environ.get("JARVIS_LLM_TIMEOUT")
    try:
        return float(raw) if raw else DEFAULT_TIMEOUT
    except ValueError:
        return DEFAULT_TIMEOUT


def model_installed(model: str, installed: Sequence[str]) -> bool:
    """Ollama lists 'name:tag'; a bare 'name' means 'name:latest'."""
    return model in installed or f"{model}:latest" in installed


class OllamaBackend:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 timeout: Optional[float] = None, temperature: float = 0.2, think: bool = False,
                 num_ctx: Optional[int] = None):
        url = (base_url or os.environ.get("JARVIS_LLM_BASE_URL") or DEFAULT_OLLAMA_URL).rstrip("/")
        if url.endswith("/v1"):          # tolerate the OpenAI-style URL being pasted
            url = url[:-3]
        self.base_url = url
        self.model = model or os.environ.get("JARVIS_LLM_MODEL") or DEFAULT_MODEL
        self.timeout = _timeout(timeout)
        self.temperature = temperature
        self.think = think
        try:
            self.num_ctx = int(num_ctx or os.environ.get("JARVIS_LLM_NUM_CTX") or DEFAULT_NUM_CTX)
        except ValueError:
            self.num_ctx = DEFAULT_NUM_CTX

    @property
    def name(self) -> str:
        return self.model

    def status(self) -> Dict[str, Any]:
        """Cheap health check: is the server up, and is the model pulled?"""
        import requests

        info: Dict[str, Any] = {"backend": "ollama", "model": self.model, "url": self.base_url,
                                "reachable": False, "model_installed": False, "installed": [], "message": ""}
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            resp.raise_for_status()
            names = [m.get("name", "") for m in resp.json().get("models", [])]
        except Exception as exc:  # any failure means "not usable right now"
            info["message"] = f"Cannot reach Ollama at {self.base_url} ({exc.__class__.__name__}). Is it running?"
            return info
        info["reachable"] = True
        info["installed"] = names
        info["model_installed"] = model_installed(self.model, names)
        info["message"] = ("Ready." if info["model_installed"]
                           else f"Ollama is running but {self.model!r} is not installed. Run: ollama pull {self.model}")
        return info

    def complete(self, messages: List[Dict[str, str]], schema: Dict[str, Any]) -> str:
        import requests  # imported here so the rest of the package needs no dependencies

        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": schema,                       # constrains output to the JSON schema
            "think": self.think,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
        }
        url = f"{self.base_url}/api/chat"
        for _ in range(3):
            try:
                resp = requests.post(url, json=body, timeout=self.timeout)
            except requests.RequestException as exc:
                raise BackendError(
                    f"could not reach Ollama at {self.base_url}. "
                    "Is it running? Try `ollama serve` in another terminal.") from exc
            if resp.status_code == 400 and "think" in body and "think" in resp.text.lower():
                body.pop("think", None)             # this model has no thinking switch; ask without it
                continue
            if resp.status_code == 501 and "format" in body and "structured output is unavailable" in resp.text.lower():
                # The planning prompt specifies JSON, which the generator still validates.
                body.pop("format")
                continue
            break
        if resp.status_code == 404 and "not found" in resp.text.lower():
            raise BackendError(f"model {self.model!r} is not installed. Run: ollama pull {self.model}")
        if resp.status_code != 200:
            raise BackendError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            return resp.json()["message"]["content"] or ""
        except (KeyError, ValueError, TypeError):
            raise BackendError("Ollama reply did not have the expected shape") from None


class OpenAICompatBackend:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 api_key: Optional[str] = None, timeout: Optional[float] = None, temperature: float = 0.2):
        self.base_url = (base_url or os.environ.get("JARVIS_LLM_BASE_URL") or DEFAULT_OPENAI_URL).rstrip("/")
        self.model = model or os.environ.get("JARVIS_LLM_MODEL") or DEFAULT_MODEL
        self.api_key = api_key or os.environ.get("JARVIS_LLM_API_KEY") or ""
        self.timeout = _timeout(timeout)
        self.temperature = temperature

    @property
    def name(self) -> str:
        return self.model

    def status(self) -> Dict[str, Any]:
        # No portable health endpoint across OpenAI-style servers; the first request is the test.
        return {"backend": "openai-compatible", "model": self.model, "url": self.base_url,
                "reachable": None, "model_installed": None, "installed": [], "message": "Not checked."}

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


class GeminiBackend:
    """Use the configured cloud model for planning without a local model server."""

    def __init__(self, model=None, timeout=None):
        from jarvis_vision.llm_guidance import make_client
        self.client = make_client(model=model, timeout=timeout or 60.0, retries=0)
        self.name = self.client.model

    def status(self):
        ready = bool(self.client.api_key)
        return {"backend": "gemini", "model": self.name, "reachable": None if ready else False,
                "model_installed": ready,
                "message": "Gemini key configured." if ready else "Set GEMINI_API_KEY to use cloud planning."}

    def complete(self, messages, schema):
        from jarvis_vision.gemini import GeminiError
        prompt = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages)
        prompt += "\nReturn JSON matching this schema:\n" + json.dumps(schema)
        try:
            return self.client.complete(prompt, temperature=0.2)
        except GeminiError as exc:
            raise BackendError(exc.friendly()) from exc


def make_backend(model: Optional[str] = None, base_url: Optional[str] = None,
                 kind: Optional[str] = None, timeout: Optional[float] = None):
    """Build the configured backend. Arguments override environment variables."""
    kind = (kind or os.environ.get("JARVIS_LLM_BACKEND") or "ollama").strip().lower()
    if kind == "gemini":
        return GeminiBackend(model=model, timeout=timeout)
    if kind == "ollama":
        return OllamaBackend(base_url=base_url, model=model, timeout=timeout)
    if kind in ("openai", "openai-compat", "openai_compat"):
        return OpenAICompatBackend(base_url=base_url, model=model, timeout=timeout)
    raise ValueError(f"unknown JARVIS_LLM_BACKEND {kind!r}; use 'ollama' or 'openai'")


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
