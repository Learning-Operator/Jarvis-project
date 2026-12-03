"""Where loop events go. An output is any callable taking a LoopEvent."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .engine import LoopEvent


class ConsoleOutput:
    """Prints what the user would see or hear. ``verbose`` also prints status changes."""

    def __init__(self, verbose: bool = False, say: Callable[[str], None] = print) -> None:
        self.verbose = verbose
        self.say = say

    def __call__(self, event: LoopEvent) -> None:
        stamp = f"[{event.t:6.1f}s]"
        if event.kind == "status":
            if self.verbose:
                self.say(f"{stamp}   (vision: step {event.step} {event.status})")
        elif event.kind == "user":
            self.say(f"{stamp} YOU:    {event.text}")
        elif event.kind == "advice":
            self.say(f"{stamp} JARVIS: {event.text}   [{event.trigger}, {event.source}]")
        else:
            self.say(f"{stamp} JARVIS: {event.text}")


class JsonlLog:
    """Appends every event, with its timings, to a JSON-lines file (for latency analysis)."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event: LoopEvent) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event.to_dict()) + "\n")
