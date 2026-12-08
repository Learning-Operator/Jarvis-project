"""Which model service the live loop talks to. Provider choice lives here, in jarvis_loop, so the
shared clients in jarvis_vision stay as they are.

Main model (the advisor that words answers, and the default step judge):

    JARVIS_MAIN_PROVIDER=gemini|openai   if set, decides
    otherwise                            Gemini when it has a key, OpenAI when only OpenAI has one,
                                         Gemini (the project default) when neither does

Step judge (who looks at the photo for plan steps), see ``make_step_judge``:

    JARVIS_JUDGE_PROVIDER=ollama|openai|gemini   if set, decides; otherwise the main provider
    JARVIS_JUDGE_CROP=1                          judge the labelled crop of the change, not the frame
    JARVIS_JUDGE_LAYOUT=1                        the model only finds the parts; code checks where they are
                                                 (``layout.LayoutJudge``); steps without layout use the usual judge
"""
from __future__ import annotations

import os
from typing import Any, Optional

MAIN_PROVIDERS = ("gemini", "openai")
JUDGE_PROVIDERS = ("ollama", "openai", "gemini")


def main_provider() -> str:
    """"gemini" or "openai". Raises RuntimeError for an unknown JARVIS_MAIN_PROVIDER."""
    chosen = (os.environ.get("JARVIS_MAIN_PROVIDER") or "").strip().lower()
    if chosen:
        if chosen not in MAIN_PROVIDERS:
            raise RuntimeError(f"unknown JARVIS_MAIN_PROVIDER {chosen!r}; use 'gemini' or 'openai'")
        return chosen
    has_gemini = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    return "openai" if os.environ.get("OPENAI_API_KEY") and not has_gemini else "gemini"


def make_client(model: Optional[str] = None, timeout: float = 20.0, retries: int = 1,
                provider: Optional[str] = None) -> Any:
    """The main-model client, tuned for conversation (short timeout, few retries). It has
    ``complete(prompt, temperature)``, ``ask_about_image(image, mime, prompt)`` and ``model``.
    Raises RuntimeError without an API key."""
    provider = provider or main_provider()
    if provider == "openai":
        from .openai_client import OpenAIClient

        client: Any = OpenAIClient(model=model, timeout=timeout, retries=retries)
        if not client.api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
        return client
    from jarvis_vision.llm_guidance import make_client as gemini_client

    try:
        return gemini_client(model, timeout=timeout, retries=retries)
    except RuntimeError:
        raise RuntimeError("no API key for the main model: set GEMINI_API_KEY, or OPENAI_API_KEY to use OpenAI.") from None


def judge_provider() -> str:
    """"ollama", "openai" or "gemini". Raises RuntimeError for an unknown JARVIS_JUDGE_PROVIDER."""
    chosen = (os.environ.get("JARVIS_JUDGE_PROVIDER") or "").strip().lower()
    if chosen:
        if chosen not in JUDGE_PROVIDERS:
            raise RuntimeError(f"unknown JARVIS_JUDGE_PROVIDER {chosen!r}; use 'ollama', 'openai' or 'gemini'")
        return chosen
    return main_provider()


def judge_crop() -> bool:
    return (os.environ.get("JARVIS_JUDGE_CROP") or "").strip().lower() in ("1", "true", "yes", "on")


def judge_layout() -> bool:
    return (os.environ.get("JARVIS_JUDGE_LAYOUT") or "").strip().lower() in ("1", "true", "yes", "on")


def make_step_judge(model: Optional[str] = None, provider: Optional[str] = None,
                    crop: Optional[bool] = None, timeout: float = 30.0, layout: Optional[bool] = None) -> Any:
    """The judge for plan steps. Raises RuntimeError when the provider has no key (Ollama needs none)."""
    provider = provider or judge_provider()
    crop = judge_crop() if crop is None else crop
    if judge_layout() if layout is None else layout:
        from .layout import LayoutJudge

        if provider == "ollama":
            from .ollama import OllamaClient
            client: Any = OllamaClient(model=model, num_predict=400)
        else:
            client = make_client(model, timeout=timeout, provider=provider)
        fallback = make_step_judge(model, provider, crop, timeout, layout=False)
        return LayoutJudge(client=client, fallback=fallback)
    if provider == "ollama":
        from .ollama import OllamaStepJudge

        return OllamaStepJudge(model=model, use_crop=crop)
    from .plan import GeminiStepJudge

    return GeminiStepJudge(client=make_client(model, timeout=timeout, provider=provider), model=model, use_crop=crop)


__all__ = ["main_provider", "make_client", "judge_provider", "judge_crop", "judge_layout", "make_step_judge",
           "MAIN_PROVIDERS", "JUDGE_PROVIDERS"]
