"""Command line: ask for instructions and print them.

    python3 -m jarvis_instructions "help me replace a bike inner tube"
    python3 -m jarvis_instructions "wire an LED" --text          # readable, not JSON
    python3 -m jarvis_instructions "anything" --demo             # no LLM server needed
    python3 -m jarvis_instructions --check                       # is the real model working?
    python3 -m jarvis_instructions "..." --model qwen3.5:4b      # try another model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .backends import BackendError, ScriptedBackend, make_backend
from .generator import GenerationError, generate_instructions
from .preflight import run_preflight

DEMO_FILE = Path(__file__).resolve().parent.parent / "examples" / "instructions" / "led_breadboard.json"


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate structured task instructions.")
    ap.add_argument("prompt", nargs="*", help="what you want to do")
    ap.add_argument("--demo", action="store_true", help="return a canned example instead of calling an LLM")
    ap.add_argument("--check", action="store_true", help="test that the configured model works, then exit")
    ap.add_argument("--text", action="store_true", help="print readable text instead of JSON")
    ap.add_argument("--model", help="model name (default: JARVIS_LLM_MODEL or qwen3.5:9b)")
    ap.add_argument("--base-url", help="server URL (default: JARVIS_LLM_BASE_URL or local Ollama)")
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args(argv)
    _load_dotenv()

    try:
        backend = ScriptedBackend([DEMO_FILE.read_text()], name="demo") if args.demo \
            else make_backend(model=args.model, base_url=args.base_url)
    except ValueError as exc:
        print(f"Bad settings: {exc}", file=sys.stderr)
        return 2
    if args.check:
        return run_preflight(backend)
    if not args.prompt:
        ap.error("give a request, or use --check")
    try:
        plan = generate_instructions(" ".join(args.prompt), backend, max_retries=args.retries)
    except ValueError as exc:
        print(f"Bad request: {exc}", file=sys.stderr)
        return 2
    except (BackendError, GenerationError) as exc:
        print(f"Failed: {exc}", file=sys.stderr)
        return 1
    print(plan.to_prompt_text() if args.text else json.dumps(plan.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
