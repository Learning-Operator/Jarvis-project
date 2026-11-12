"""Watch the whole loop run on a scripted build: no camera, microphone or model needed.

    python -m jarvis_loop.demo                                  # examples/builds/tiny_tower.json
    python -m jarvis_loop.demo path/to/build.json --log loop.jsonl --verbose
    python -m jarvis_loop.demo --gemini                         # advice from the main model (needs GEMINI_API_KEY)
    python -m jarvis_loop.demo --plan examples/instructions/paper_airplane.json   # a plain-language plan

The script builds every step correctly, except one step where it first makes a
mistake, asks a question, puts a hand in the way, and then fixes it. The last
step waits long enough to trigger an idle hint.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Tuple, Union

from jarvis_vision.models import BuildSpec, Entity, SceneState
from jarvis_vision.pipeline import MonitorPipeline

from .engine import LoopEngine
from .outputs import ConsoleOutput, JsonlLog

DEFAULT_BUILD = Path(__file__).resolve().parent.parent / "examples" / "builds" / "tiny_tower.json"
FRAME_SECONDS = 0.5
STABLE_FRAMES = 3

# ("frame", SceneState) | ("say", str) | ("wait", seconds)
Action = Tuple[str, Union[SceneState, str, float]]


class SceneDetector:
    """Detector for scripted runs: each 'frame' already is the SceneState."""

    def detect(self, frame: SceneState, timestamp: float) -> SceneState:
        return replace(frame, timestamp=timestamp)


def mistaken(e: Entity) -> Entity:
    """The same entity with one thing wrong: its color if it has one, otherwise its place."""
    if "color" in e.attributes:
        wrong = "green" if e.attributes["color"] != "green" else "red"
        return replace(e, attributes={**e.attributes, "color": wrong})
    return replace(e, location=(e.location[0] + 1,) + tuple(e.location[1:]))


def script(build: BuildSpec, mistake_step: int = 2, idle_wait: float = 0.0) -> List[Action]:
    def scene(entities, hand=False):
        return SceneState(timestamp=0.0, entities=list(entities), hand_present=hand, domain=build.domain)

    def hold(s: SceneState, n: int = STABLE_FRAMES) -> List[Action]:
        return [("frame", s)] * n

    actions: List[Action] = []
    last = len(build.steps)
    for step in build.steps:
        done = build.expected_through(step.index)
        actions += hold(scene(build.expected_through(step.index - 1)))
        if step.index == mistake_step:
            wrong = done[:-1] + [mistaken(done[-1])]
            actions += hold(scene(wrong))
            actions.append(("say", "Is this the right piece?"))
            actions += hold(scene(wrong, hand=True), 2)
            actions += hold(scene(done[:-1]))
        if step.index == last and idle_wait:
            actions.append(("wait", idle_wait))
        actions += hold(scene(done))
    return actions


def plan_script(plan, mistake_step: int = 2, idle_wait: float = 0.0) -> List[Action]:
    """The same story for a plain-language plan. Each 'frame' is the verdict the vision model
    would give (see plan.ScriptedJudge): working on it, one mistake that gets fixed, done."""
    def verdict(state: str, **kw) -> Action:
        return ("frame", {"state": state, "confidence": 0.9, **kw})

    actions: List[Action] = []
    for step in plan.steps:
        actions.append(verdict("in_progress", seen="The step is under way."))
        if step.index == mistake_step:
            problem = step.common_mistakes[0] if step.common_mistakes else "That does not match this step."
            actions.append(verdict("mistake", seen="Something is off.", problem=problem,
                                   fix=f"Undo it and try again: {step.instruction}"))
            actions.append(("say", "Is this right?"))
            actions.append(verdict("unclear", seen="A hand is in the way."))
            actions.append(verdict("in_progress", seen="The mistake is undone."))
        if step.index == len(plan.steps) and idle_wait:
            actions.append(("wait", idle_wait))
        actions.append(verdict("done", seen=step.expected_result))
    return actions


def run(build: BuildSpec, actions: List[Action], engine: LoopEngine) -> LoopEngine:
    t = 0.0
    engine.start(t)
    for kind, value in actions:
        if kind == "frame":
            t += FRAME_SECONDS
            engine.on_frame(value, t)
        elif kind == "say":
            engine.on_speech(value, t)
        else:
            t += value
        engine.tick(t)
    return engine


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run the live loop on a scripted build.")
    ap.add_argument("build", nargs="?", default=str(DEFAULT_BUILD))
    ap.add_argument("--log", help="also write every event to this JSON-lines file")
    ap.add_argument("--verbose", action="store_true", help="also print vision status changes")
    ap.add_argument("--idle-after", type=float, default=10.0, help="seconds without progress before a hint")
    ap.add_argument("--gemini", action="store_true", help="get advice from the main model (needs GEMINI_API_KEY)")
    ap.add_argument("--model", help="main model name (default: GEMINI_MODEL or gemini-3.8-flash)")
    ap.add_argument("--plan", help="run a TaskInstructions plan (examples/instructions/) instead of a build")
    args = ap.parse_args(argv)
    plan = None
    try:
        outputs = [ConsoleOutput(verbose=args.verbose)]
        if args.log:
            outputs.append(JsonlLog(args.log))
        if args.plan:
            from .plan import PlanPipeline, ScriptedJudge, load_plan, plan_intro

            plan = load_plan(args.plan)
            pipeline = PlanPipeline(plan, ScriptedJudge(), min_interval=0.0)
            build = pipeline.build
            engine = LoopEngine(pipeline, outputs=outputs, idle_after=args.idle_after, intro=plan_intro(plan),
                                finished_text="Task complete. Nice work!")
        else:
            build = BuildSpec.from_dict(json.loads(Path(args.build).read_text(encoding="utf-8")))
            pipeline = MonitorPipeline(SceneDetector(), build, stable_frames=STABLE_FRAMES)
            engine = LoopEngine(pipeline, outputs=outputs, idle_after=args.idle_after)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        print(f"Could not read the build file: {exc!r}", file=sys.stderr)
        return 2
    if args.gemini:
        from .live import make_advisor

        try:
            engine.advisor = make_advisor(args.model)
        except RuntimeError as exc:
            print(f"Could not start: {exc}", file=sys.stderr)
            return 2
    print(f"Build: {build.name} ({len(build.steps)} steps), scripted run\n")
    mistake_step, idle_wait = min(2, len(build.steps)), args.idle_after + 1
    actions = plan_script(plan, mistake_step, idle_wait) if plan else script(build, mistake_step, idle_wait)
    run(build, actions, engine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
