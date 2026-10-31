"""Check what is in front of you against one step of a build, from the command line.

    python3 -m jarvis_vision.check BUILD.json ITEMS.json --step 2
    python3 -m jarvis_vision.check BUILD.json ITEMS.json --step 2 --hand

BUILD.json : a build spec (see examples/builds/)
ITEMS.json : either a list of items, or a scene object {"entities": [...]}.
             Items use the schema-0.2 form (kind, attributes, location, orientation).
             For LEGO, the shorthand piece_type/color/x/y/layer/rotation also works.
--hand     : pretend a hand is in the frame (result will be "uncertain").
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .models import BuildSpec, Entity, EntityError, ErrorType, SceneState, Status
from .verifier import verify


def _num(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def _where(e: Entity) -> str:
    return "(" + ", ".join(_num(c) for c in e.location) + ")"


def _label(e: Entity) -> str:
    attrs = ", ".join(f"{k}={v}" for k, v in sorted(e.attributes.items()))
    return f"{e.kind} ({attrs})" if attrs else e.kind


def describe(e: Entity) -> str:
    text = f"{_label(e)} at {_where(e)}"
    if e.orientation is not None:
        text += f", orientation {_num(e.orientation)}"
    return text


def explain(err: EntityError) -> str:
    t, exp, obs = err.error_type, err.expected, err.observed
    if t == ErrorType.WRONG_ATTRIBUTE:
        names = [n for n in (err.detail or "").split(",") if n]
        want = ", ".join(str(exp.attributes.get(n)) for n in names)
        have = ", ".join(str(obs.attributes.get(n)) for n in names)
        return f"Wrong {', '.join(names)}: expected {want}, found {have} ({exp.kind} at {_where(exp)})."
    if t == ErrorType.WRONG_ORIENTATION:
        return (f"Wrong orientation: {_label(obs)} at {_where(obs)} is at "
                f"{_num(obs.orientation)} degrees, should be {_num(exp.orientation)}.")
    if t == ErrorType.WRONG_LOCATION:
        return f"Wrong place: {_label(obs)} is at {_where(obs)}, should be at {_where(exp)}."
    if t == ErrorType.WRONG_KIND:
        return f"Wrong kind of item: expected {describe(exp)} but found {obs.kind}."
    if t == ErrorType.MISSING_ITEM:
        return f"Missing item from an earlier step: {describe(exp)}."
    hint = ""
    if err.detail and err.detail.startswith("belongs_to_step_"):
        hint = f" (this belongs to step {err.detail.rsplit('_', 1)[1]}: you may be ahead)"
    return f"Extra item that is not part of this step: {describe(obs)}{hint}."


def load_scene(path: str, hand: bool, default_domain: str) -> SceneState:
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        data = {"entities": data}
    data.setdefault("timestamp", 0.0)
    data.setdefault("domain", default_domain)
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
    ap = argparse.ArgumentParser(description="Check items against a build step.")
    ap.add_argument("build")
    ap.add_argument("items")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--hand", action="store_true", help="simulate a hand in the frame")
    args = ap.parse_args(argv)

    try:
        build = BuildSpec.from_dict(json.loads(Path(args.build).read_text()))
        scene = load_scene(args.items, args.hand, build.domain)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        print(f"Could not read the input files: {exc!r}", file=sys.stderr)
        return 2
    if not any(s.index == args.step for s in build.steps):
        print(f"The build only has steps 1 to {len(build.steps)}.", file=sys.stderr)
        return 2

    step = next(s for s in build.steps if s.index == args.step)
    try:
        result = verify(scene, build, args.step)
    except ValueError as exc:
        print(f"Cannot check: {exc}", file=sys.stderr)
        return 2
    print(f"Build: {build.name} (domain: {build.domain})")
    print(f"Step {args.step}: {step.instruction}")
    print(f"You gave me {len(scene.entities)} item(s).\n")
    print(HEADLINE[result.status])
    if result.reason:
        print(f"  Reason: {result.reason.replace('_', ' ')}")
    for err in result.errors:
        print(f"  - {explain(err)}")
    if result.pending:
        print("  Still to place this step:")
        for e in result.pending:
            print(f"  - {describe(e)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
