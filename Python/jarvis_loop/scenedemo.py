"""A misplaced part caught during its step, on synthetic frames: what changed → the model → the fix.

    python -m jarvis_loop.scenedemo                        # scripted judge: no model, no key
    python -m jarvis_loop.scenedemo --judge ollama         # local Qwen-VL (JARVIS_VISION_MODEL, OLLAMA_HOST)
    python -m jarvis_loop.scenedemo --judge openai         # OPENAI_API_KEY, OPENAI_MODEL
    python -m jarvis_loop.scenedemo --judge gemini --save out/ --log demo.jsonl
    python -m jarvis_loop.scenedemo --judge ollama --layout   # the model finds parts, code checks positions

Two steps on a mat seen from above: a blue block in the top-left corner, then a red block touching the
blue one's right side. The red block is first put down a hand's width too far right, then pushed over.
Frames go at 4 a second through FrameGate(still_frames=3), the scene watcher (``scene.SceneWatcher``),
PlanPipeline and LoopEngine, as in a web session. Each look prints the model's time and the time from
the settled frame to what JARVIS says; ``--save`` writes the settled frames and the three-panel
pictures the model was shown. With a real judge these are real model times on this machine (the
frames are drawings, so the model's accuracy here says little about photos).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PLAN: Dict[str, Any] = {
    "schema_version": "1.0.0",
    "title": "Place two blocks",
    "goal": "A blue block in the top-left corner of the green mat with a red block touching its right side.",
    "needs_clarification": False, "clarifying_questions": [], "assumptions": ["The camera looks straight down at the mat."],
    "materials": [{"name": "blue block", "kind": "material", "quantity": "1"},
                  {"name": "red block", "kind": "material", "quantity": "1"}],
    "safety_notes": [],
    "steps": [
        {"index": 1, "title": "Blue block", "instruction": "Put the blue block in the top-left corner of the green mat.",
         "expected_result": "A blue block sits in the top-left corner of the green mat.",
         "materials_used": ["blue block"], "common_mistakes": ["Putting it in another corner."]},
        {"index": 2, "title": "Red block", "instruction": "Put the red block directly to the right of the blue block, touching it.",
         "expected_result": "The red block sits right next to the blue block, on its right, with no gap between them.",
         "materials_used": ["red block"], "common_mistakes": ["Leaving a gap between the blocks.",
                                                               "Putting the red block below the blue one."]},
    ],
}

MAT = (60, 70, 480, 340)            # x, y, w, h of the green mat in a 640x480 frame
BLUE = (80, 90, 90, 60)
RED_GAP = (250, 90, 90, 60)         # 80 px of mat between the blocks
RED_OK = (170, 90, 90, 60)
SCRIPT = [
    ("empty mat", []),
    ("blue block in the corner", [(BLUE, (200, 90, 40))]),
    ("red block a hand's width too far right (mistake)", [(BLUE, (200, 90, 40)), (RED_GAP, (40, 40, 210))]),
    ("red block pushed against the blue one", [(BLUE, (200, 90, 40)), (RED_OK, (40, 40, 210))]),
]
SCRIPTED = [
    {"state": "in_progress", "confidence": 0.9, "seen": "An empty green mat."},
    {"state": "done", "confidence": 0.9, "seen": "A blue block in the top-left corner of the mat."},
    {"state": "mistake", "confidence": 0.85, "seen": "A red block to the right of the blue one, with a gap.",
     "problem": "There is a gap between the red and the blue block.", "fix": "Slide the red block left until it touches the blue one."},
    {"state": "done", "confidence": 0.9, "seen": "The red block touches the blue block's right side."},
]


def draw(parts: List[Any], seed: int) -> Any:
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed)
    img = np.full((480, 640, 3), (150, 170, 190), np.uint8)
    x, y, w, h = MAT
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 140, 60), -1)
    for (bx, by, bw, bh), color in parts:
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), color, -1)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), tuple(int(c * 0.6) for c in color), 2)
    noise = rng.integers(-4, 5, img.shape[:2] + (1,))
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


class _Scripted:
    name = "scripted (demo)"

    def __init__(self) -> None:
        self.replies = list(SCRIPTED)

    def judge(self, frame: Any, plan: Any, step: int, crop: Any = False) -> Dict[str, Any]:
        return self.replies.pop(0) if self.replies else {"state": "in_progress", "confidence": 0.9, "seen": ""}


class _Timed:
    """Wraps a judge to print how long each look took and keep what it was shown."""

    def __init__(self, judge: Any) -> None:
        self.inner, self.name = judge, getattr(judge, "name", "judge")
        self.use_crop = getattr(judge, "use_crop", False)
        self.shown: List[Any] = []
        from .plan import _takes_crop
        if not _takes_crop(judge):          # e.g. the layout judge: whole frames only, so offer no crop
            self.judge = self._whole_frame  # type: ignore[method-assign]

    def _whole_frame(self, frame: Any, plan: Any, step: int) -> Dict[str, Any]:
        return self.judge_any(frame, plan, step, False)

    def judge(self, frame: Any, plan: Any, step: int, crop: Any = False) -> Dict[str, Any]:
        return self.judge_any(frame, plan, step, crop)

    def judge_any(self, frame: Any, plan: Any, step: int, crop: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        verdict = self.inner.judge(frame, plan, step, crop=crop) if crop else self.inner.judge(frame, plan, step)
        ms = round((time.perf_counter() - t0) * 1000)
        usage = getattr(self.inner, "last_usage", None) or {}
        tokens = f", {usage.get('input_tokens', 0)} in / {usage.get('output_tokens', 0)} out tokens" if usage else ""
        print(f"    model looked at {'what changed' if crop else 'the whole frame'}: "
              f"{verdict.get('state')} ({verdict.get('confidence')}) in {ms} ms{tokens}")
        self.shown.append(frame)
        return verdict


def main(argv: Optional[List[str]] = None) -> int:
    import cv2

    from jarvis_instructions.models import TaskInstructions
    from jarvis_vision.preprocess import FrameGate

    from .engine import LoopEngine
    from .outputs import JsonlLog
    from .plan import PlanPipeline
    from .scene import SceneWatcher

    ap = argparse.ArgumentParser(description="A misplaced part caught during its step, on synthetic frames.")
    ap.add_argument("--judge", default="scripted", choices=["scripted", "ollama", "openai", "gemini"])
    ap.add_argument("--model", help="model name for the judge (default: the provider's setting)")
    ap.add_argument("--layout", action="store_true",
                    help="the model only finds the parts; code checks where they are (jarvis_loop.layout)")
    ap.add_argument("--save", help="write the settled frames and what the model was shown to this folder")
    ap.add_argument("--log", help="write every event to this JSON-lines file")
    args = ap.parse_args(argv)

    if args.judge == "scripted":
        inner: Any = _Scripted()
    else:
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        from .providers import make_step_judge
        inner = make_step_judge(args.model, provider=args.judge, layout=args.layout or None)
    plan = TaskInstructions.from_dict(PLAN)
    if hasattr(inner, "prepare"):            # the layout judge works out each step's checks once, up front
        t0 = time.perf_counter()
        inner.prepare(plan)
        print(f"Worked out the layout checks for {len(plan.steps)} steps in {round((time.perf_counter() - t0) * 1000)} ms.")
    judge = _Timed(inner)
    pipeline = PlanPipeline(plan, judge, gate=FrameGate(still_frames=3), fast=SceneWatcher(), min_interval=0.0)

    def show(event: Any) -> None:
        if event.kind in ("advice", "step", "finished", "status"):
            took = event.timings_ms.get("settle_to_event")
            extra = f"   ({took} ms from the settled frame)" if took is not None else ""
            box = f"  box {event.correction['box']}" if getattr(event, "correction", None) else ""
            if event.kind != "status":
                print(f"    JARVIS: {event.text}{extra}{box}")

    outputs = [show] + ([JsonlLog(args.log)] if args.log else [])
    engine = LoopEngine(pipeline, None, outputs=outputs, intro=[])
    engine.start(0.0)
    save = Path(args.save) if args.save else None
    if save:
        save.mkdir(parents=True, exist_ok=True)
    t, seed = 0.0, 0
    for n, (what, parts) in enumerate(SCRIPT):
        print(f"[{n}] {what}   (on step {pipeline.step})")
        shown = len(judge.shown)
        for k in range(5):                       # a hand puts it down, then four still frames
            seed += 1
            t += 0.25
            frame = draw(parts, seed)
            if k == 0 and n > 0:
                cv2.ellipse(frame, (330, 300), (130, 80), 20, 0, 360, (120, 160, 220), -1)
            engine.on_frame(frame, t)
        if save:
            cv2.imwrite(str(save / f"{n:02d}_frame.png"), frame)
            for i, img in enumerate(judge.shown[shown:]):
                cv2.imwrite(str(save / f"{n:02d}_shown{i}.png"), img)
    print(f"Model looks: {pipeline.checks}. Times are this machine's; the frames are drawings, not photos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
