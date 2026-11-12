"""One-command check that the real model works: ``python3 -m jarvis_instructions --check``.

Run this before a demo. It reports, in order: can we reach the server, is the model
pulled, and how long does one real generation take. Each failure says what to try.
"""
from __future__ import annotations

import time
from typing import Any, Callable

from .backends import BackendError
from .generator import GenerationError, generate_instructions

CHECK_PROMPT = "Fold a paper airplane that flies far."
SLOW_SECONDS = 60.0


def run_preflight(backend: Any, say: Callable[[str], None] = print) -> int:
    """Return 0 when everything works, 1 otherwise."""
    say(f"model: {getattr(backend, 'name', 'unknown')}   backend: {type(backend).__name__}")

    status = backend.status() if hasattr(backend, "status") else {}
    if status.get("reachable") is False:
        say(f"FAIL  {status.get('message', 'server not reachable')}")
        say("      Try: start Ollama (`ollama serve`). If you installed Ollama on Windows but run this")
        say("      from WSL, install Ollama inside WSL instead (see docs/instructions/README.md).")
        return 1
    if status.get("model_installed") is False:
        say(f"FAIL  {status.get('message')}")
        installed = status.get("installed") or []
        say("      Installed models: " + (", ".join(installed) if installed else "(none)"))
        return 1
    if status.get("reachable"):
        say("ok    server reachable, model installed")

    say(f"...   generating a test plan ({CHECK_PROMPT!r}); this is the slow part")
    start = time.monotonic()
    try:
        plan = generate_instructions(CHECK_PROMPT, backend, max_retries=1)
    except (BackendError, GenerationError) as exc:
        say(f"FAIL  {exc}")
        return 1
    seconds = time.monotonic() - start

    say(f"ok    got a valid plan with {len(plan.steps)} steps in {seconds:.0f}s "
        f"({plan.meta['attempts']} attempt(s))")
    if plan.meta["attempts"] > 1:
        say("      Needed a retry: the model slipped on the format once. Fine, but watch the evaluate report.")
    if seconds > SLOW_SECONDS:
        say(f"WARN  {seconds:.0f}s is slow for a live demo. Try a smaller model (for example qwen3.5:4b),")
        say("      or pre-load the example buttons in the web page so the demo never waits on the model.")
    return 0
