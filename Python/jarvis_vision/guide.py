"""Walk through a build one step at a time: say what is needed, then check the result.

    python3 -m jarvis_vision.guide BUILD.json ITEMS.json
    python3 -m jarvis_vision.guide BUILD.json ITEMS.json --start 3

ITEMS.json stands in for the camera: edit/save it as you build (same format as the
check tool). At each step the guide prints what to grab and where it goes, waits,
re-reads ITEMS.json when you press Enter, and moves on only when the step is correct.

Commands at the prompt:  Enter = check   ? = show the step again   b = back
                         s = skip step   h = pretend a hand is in the way   q = quit
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, List, Optional

from .check import HEADLINE, describe, explain, load_scene
from .models import BuildSpec, Entity, Status
from .verifier import verify


def _label(e: Entity) -> str:
    attrs = ", ".join(f"{k}={v}" for k, v in sorted(e.attributes.items()))
    return f"{e.kind} ({attrs})" if attrs else e.kind


def shopping_list(entities: List[Entity]) -> List[str]:
    counts = Counter(_label(e) for e in entities)
    return [f"{n} x {name}" for name, n in sorted(counts.items())]


def step_card(build: BuildSpec, index: int) -> str:
    step = next(s for s in build.steps if s.index == index)
    lines = [f"--- Step {index} of {len(build.steps)}: {step.instruction}",
             "  Grab:"]
    lines += [f"    {item}" for item in shopping_list(step.adds)]
    lines.append("  Then place:")
    lines += [f"    {describe(e)}" for e in step.adds]
    return "\n".join(lines)


def run(build: BuildSpec, items_path: str, start: int = 1,
        ask: Callable[[str], str] = input, say: Callable[[str], None] = print) -> bool:
    """Returns True if the whole build was completed."""
    n_steps = len(build.steps)
    say(f"Build: {build.name} (domain: {build.domain}), {n_steps} step(s).")
    say("Everything you need for the whole build:")
    for item in shopping_list(build.expected_through(n_steps)):
        say(f"  {item}")
    say("")

    step, hand = start, False
    say(step_card(build, step))
    while True:
        try:
            cmd = ask("\n[Enter]=check  ?=again  b=back  s=skip  h=hand  q=quit > ").strip().lower()
        except EOFError:
            return False
        if cmd == "q":
            say("Stopped.")
            return False
        if cmd == "?":
            say(step_card(build, step))
            continue
        if cmd == "h":
            hand = not hand
            say(f"Pretending a hand is {'in' if hand else 'not in'} the way.")
            continue
        if cmd in ("b", "s"):
            step = max(1, step - 1) if cmd == "b" else min(n_steps, step + 1)
            say(step_card(build, step))
            continue
        if cmd:
            say("Unknown command.")
            continue
        try:
            scene = load_scene(items_path, hand, build.domain)
            result = verify(scene, build, step)
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            say(f"Could not read {items_path}: {exc!r}")
            continue
        say(HEADLINE[result.status])
        for err in result.errors:
            say(f"  - {explain(err)}")
        if result.status == Status.IN_PROGRESS:
            say("  Still to place:")
            for e in result.pending:
                say(f"  - {describe(e)}")
        if result.status == Status.CORRECT:
            if step >= n_steps:
                say("\nBuild complete. Nice work!")
                return True
            step += 1
            say("\nStep done. Next:\n")
            say(step_card(build, step))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step-by-step build guide.")
    ap.add_argument("build")
    ap.add_argument("items", help="items file that stands in for the camera")
    ap.add_argument("--start", type=int, default=1)
    args = ap.parse_args(argv)
    try:
        build = BuildSpec.from_dict(json.loads(Path(args.build).read_text()))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"Could not read the build file: {exc!r}", file=sys.stderr)
        return 2
    if not any(s.index == args.start for s in build.steps):
        print(f"The build only has steps 1 to {len(build.steps)}.", file=sys.stderr)
        return 2
    run(build, args.items, args.start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
