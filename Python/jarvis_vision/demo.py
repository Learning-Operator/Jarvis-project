"""Try the whole guide with no camera and no files: you play the builder.

    python3 -m jarvis_vision.demo                      # the stacked_bricks example
    python3 -m jarvis_vision.demo path/to/build.json

At each step it says what to grab and place. Then you pretend to build:
    p = place this step's pieces correctly
    w = place them, but one piece comes out the wrong colour (a mistake)
    f = fix the mistake (the only thing you can do once you have made one)
    h = a hand is in the way (toggle)
    q = quit
It checks after every action and only moves on when the step is correct.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable, List, Optional

from .check import HEADLINE, describe, explain
from .guide import shopping_list, step_card
from .models import BuildSpec, SceneState, Status
from .verifier import verify

DEFAULT = Path(__file__).resolve().parent.parent / "examples/builds/stacked_bricks.json"
WRONG_COLOR = {"red": "green", "blue": "green", "yellow": "green"}


def run(build: BuildSpec, ask: Callable[[str], str] = input, say: Callable[[str], None] = print) -> bool:
    n = len(build.steps)
    say(f"Build: {build.name}, {n} step(s). You need in total:")
    for item in shopping_list(build.expected_through(n)):
        say(f"  {item}")
    step, hand, mistake = 1, False, False
    placed_this_step: Optional[list] = None
    say("\n" + step_card(build, step))
    while True:
        try:
            cmd = ask("\n[p]=place correctly  [w]=place with a mistake  [f]=fix  [h]=hand  [q]=quit > ").strip().lower()
        except EOFError:
            return False
        if cmd == "q":
            return False
        if cmd == "h":
            hand = not hand
        elif cmd in ("p", "w", "f"):
            if mistake and cmd != "f":
                say("The wrong piece is still on the table. Fix it first (type f).")
                continue
            if cmd == "f" and not mistake:
                say("Nothing to fix right now.")
                continue
            if placed_this_step is not None and cmd != "f":
                say("This step's pieces are already placed.")
                continue
            spec = next(s for s in build.steps if s.index == step).adds
            placed_this_step = list(spec)
            mistake = cmd == "w"
            if mistake:
                e = spec[0]
                color = e.attributes.get("color")
                placed_this_step[0] = replace(e, attributes={**e.attributes, "color": WRONG_COLOR.get(color, "pink")})
        else:
            say("Use p, w, f, h or q.")
            continue
        entities = build.expected_through(step - 1) + (placed_this_step or [])
        result = verify(SceneState(timestamp=0.0, entities=entities, hand_present=hand,
                                   domain=build.domain), build, step)
        say(HEADLINE[result.status])
        for err in result.errors:
            say(f"  - {explain(err)}")
        if result.status == Status.IN_PROGRESS and placed_this_step is None:
            say("  Still to place:")
            for e in result.pending:
                say(f"  - {describe(e)}")
        if result.status == Status.CORRECT:
            if step >= n:
                say("\nBuild complete. Nice work!")
                return True
            step, placed_this_step, mistake = step + 1, None, False
            say("\nStep done. Next:\n")
            say(step_card(build, step))


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    path = Path(args[0]) if args else DEFAULT
    try:
        build = BuildSpec.from_dict(json.loads(path.read_text()))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"Could not read the build file {path}: {exc!r}", file=sys.stderr)
        return 2
    run(build)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
