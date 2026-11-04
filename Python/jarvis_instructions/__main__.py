"""Command line: ask for instructions and print them.

    python3 -m jarvis_instructions "help me replace a bike inner tube"
    python3 -m jarvis_instructions "wire an LED" --text          # readable, not JSON
    python3 -m jarvis_instructions "anything" --demo             # no LLM server needed
    python3 -m jarvis_instructions "..." --model ministral-3:8b  # try another model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .backends import BackendError, OpenAICompatBackend, ScriptedBackend
from .generator import GenerationError, generate_instructions

DEMO_FILE = Path(__file__).resolve().parent.parent / "examples" / "instructions" / "led_breadboard.json"


def make_backend(args: argparse.Namespace):
    if args.demo:
        return ScriptedBackend([DEMO_FILE.read_text()], name="demo")
    return OpenAICompatBackend(base_url=args.base_url, model=args.model)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate structured task instructions.")
    ap.add_argument("prompt", nargs="+", help="what you want to do")
    ap.add_argument("--demo", action="store_true", help="return a canned example instead of calling an LLM")
    ap.add_argument("--text", action="store_true", help="print readable text instead of JSON")
    ap.add_argument("--model", help="model name on the server (default: JARVIS_LLM_MODEL or qwen3.5:9b)")
    ap.add_argument("--base-url", help="server URL (default: JARVIS_LLM_BASE_URL or local Ollama)")
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args(argv)
    try:
        plan = generate_instructions(" ".join(args.prompt), make_backend(args), max_retries=args.retries)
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
