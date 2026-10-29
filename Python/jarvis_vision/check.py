"""Check a set of pieces against one step of a build, from the command line.

    python3 -m jarvis_vision.check BUILD.json PIECES.json --step 2
    python3 -m jarvis_vision.check BUILD.json PIECES.json --step 2 --hand

BUILD.json  : a build spec (see examples/builds/tiny_tower.json)
PIECES.json : either a list of pieces, or a scene object {"pieces": [...]}.
              A piece needs piece_type, color, x, y; layer, rotation and
              confidence are optional (0, 0 and 1.0).
--hand      : pretend a hand is in the frame (result will be "uncertain").
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .models import BuildSpec, ErrorType, Piece, PieceError, SceneState, Status
from .verifier import verify


def describe(p: Piece) -> str:
    return (f"{p.color} {p.piece_type} at (x={p.x}, y={p.y}, layer={p.layer}), "
            f"rotation {p.rotation}")


def explain(e: PieceError) -> str:
    t, exp, obs = e.error_type, e.expected, e.observed
    if t == ErrorType.WRONG_COLOR:
        return f"Wrong color: expected {exp.color} but found {obs.color} ({describe(exp)})."
    if t == ErrorType.WRONG_ORIENTATION:
        return (f"Wrong rotation: {obs.color} {obs.piece_type} is turned {obs.rotation} "
                f"degrees, should be {exp.rotation}.")
    if t == ErrorType.WRONG_POSITION:
        return (f"Wrong place: {obs.color} {obs.piece_type} is at "
                f"(x={obs.x}, y={obs.y}, layer={obs.layer}), should be at "
                f"(x={exp.x}, y={exp.y}, layer={exp.layer}).")
    if t == ErrorType.WRONG_PIECE:
        return f"Wrong piece: expected {describe(exp)} but found a {obs.piece_type}."
    if t == ErrorType.MISSING_PIECE:
        return f"Missing piece from an earlier step: {describe(exp)}."
    hint = ""
    if e.detail and e.detail.startswith("belongs_to_step_"):
        hint = f" (this belongs to step {e.detail.rsplit('_', 1)[1]}: you may be ahead)"
    return f"Extra piece that is not part of this step: {describe(obs)}{hint}."


def load_scene(path: str, hand: bool) -> SceneState:
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        data = {"pieces": data}
    data.setdefault("timestamp", 0.0)
    if hand:
        data["hand_present"] = True
    return SceneState.from_dict(data)


HEADLINE = {
    Status.CORRECT: "CORRECT: this step is done and everything matches.",
    Status.IN_PROGRESS: "IN PROGRESS: nothing wrong so far, but the step is not finished.",
    Status.INCORRECT: "INCORRECT: something is wrong.",
    Status.UNCERTAIN: "UNCERTAIN: cannot tell.",
}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Check pieces against a build step.")
    ap.add_argument("build")
    ap.add_argument("pieces")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--hand", action="store_true", help="simulate a hand in the frame")
    args = ap.parse_args(argv)

    try:
        build = BuildSpec.from_dict(json.loads(Path(args.build).read_text()))
        scene = load_scene(args.pieces, args.hand)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        print(f"Could not read the input files: {exc!r}", file=sys.stderr)
        return 2
    if not any(s.index == args.step for s in build.steps):
        print(f"The build only has steps 1 to {len(build.steps)}.", file=sys.stderr)
        return 2

    step = next(s for s in build.steps if s.index == args.step)
    result = verify(scene, build, args.step)
    print(f"Build: {build.name}")
    print(f"Step {args.step}: {step.instruction}")
    print(f"You gave me {len(scene.pieces)} piece(s).\n")
    print(HEADLINE[result.status])
    if result.reason:
        print(f"  Reason: {result.reason.replace('_', ' ')}")
    for e in result.errors:
        print(f"  - {explain(e)}")
    if result.pending:
        print("  Still to place this step:")
        for p in result.pending:
            print(f"  - {describe(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
