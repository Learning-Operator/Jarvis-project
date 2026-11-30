"""The fast breadboard corrections end to end, on synthetic frames (no camera, model or key needed).

    python -m jarvis_loop.fastdemo                      # the blink_led build with two mistakes
    python -m jarvis_loop.fastdemo --save frames/       # also write each settled frame and the labelled crop
    python -m jarvis_loop.fastdemo --log demo.jsonl     # every event with timings_ms

Frames are cv2 drawings of a breadboard under a random perspective (``synth.SynthBoard``), fed at
4 frames a second through FrameGate(still_frames=2), the board check, PlanPipeline and LoopEngine.
The times printed are this machine's processing time on synthetic frames, from the settled frame to
the event; they leave out the camera, the frame interval, the gate's still frames and speech.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

R1 = {"kind": "resistor", "holes": ["c1", "c5"]}
LED = {"kind": "led", "holes": ["d5", "d6"]}
W1 = {"kind": "wire", "holes": ["a6", "t-6"]}
SCRIPT = [
    ("empty board", []),
    ("resistor, leg 2 one column right (mistake)", [{"kind": "resistor", "holes": ["c1", "c6"]}]),
    ("resistor fixed", [R1]),
    ("LED one hole right (mistake)", [R1, {"kind": "led", "holes": ["d6", "d7"]}]),
    ("LED fixed, wire not yet", [R1, LED]),
    ("ground jumper to the rail", [R1, LED, W1]),
    ("jumper from the Arduino GND to t-1", [R1, LED, W1, {"kind": "wire", "holes": ["t-1"], "off": "left"}]),
]


class _NoModel:
    """Stands in for the vision model: the board check answers every build step here."""
    name = "no model (demo)"

    def judge(self, frame, plan, step, crop=False):
        return {"state": "in_progress", "confidence": 0.9, "seen": "demo: no model"}


def main(argv: Optional[List[str]] = None) -> int:
    import cv2

    from jarvis_circuit import load_circuit, to_task_instructions
    from jarvis_vision.preprocess import FrameGate

    from .engine import LoopEngine
    from .fastcheck import FastChecker
    from .outputs import ConsoleOutput, JsonlLog
    from .plan import PlanPipeline
    from .synth import SynthBoard

    ap = argparse.ArgumentParser(description="Fast breadboard corrections on synthetic frames.")
    ap.add_argument("--circuit", default=str(Path(__file__).resolve().parent.parent / "examples" / "circuits" / "blink_led.json"))
    ap.add_argument("--seed", type=int, default=7, help="camera angle of the synthetic board")
    ap.add_argument("--save", help="write the settled frames and labelled crops to this folder")
    ap.add_argument("--log", help="write every event to this JSON-lines file")
    args = ap.parse_args(argv)

    plan = to_task_instructions(load_circuit(args.circuit))
    scene = SynthBoard(seed=args.seed)
    fast = FastChecker.for_plan(plan, scene.grid())
    pipeline = PlanPipeline(plan, _NoModel(), gate=FrameGate(still_frames=2), fast=fast, min_interval=0.0)
    printed = []

    def show(event):
        printed.append(event)
        if event.kind in ("advice", "step", "finished"):
            took = event.timings_ms.get("settle_to_event")
            extra = f"   ({took} ms from the settled frame)" if took is not None else ""
            print(f"    JARVIS: {event.text}{extra}")

    outputs = [show] + ([JsonlLog(args.log)] if args.log else [])
    engine = LoopEngine(pipeline, None, outputs=outputs, intro=[])
    engine.start(0.0)
    save = Path(args.save) if args.save else None
    if save:
        save.mkdir(parents=True, exist_ok=True)
    t, seed = 0.0, 0
    for n, (what, parts) in enumerate(SCRIPT):
        print(f"[{n}] {what}")
        for k in range(4):                      # a hand puts it down, then three still frames
            seed += 1
            t += 0.25
            frame = scene.frame(parts, seed=seed)
            if k == 0:
                cv2.ellipse(frame, (320, 240), (140, 90), 20, 0, 360, (120, 160, 220), -1)
            engine.on_frame(frame, t)
        if save:
            cv2.imwrite(str(save / f"{n:02d}_frame.png"), frame)
            change = pipeline.last_fast.change if pipeline.last_fast is not None else None
            if change is not None and change.crop is not None:
                cv2.imwrite(str(save / f"{n:02d}_crop.png"), change.crop)
    print(f"Model looks: {pipeline.checks} (first look only); board-check verdicts: {pipeline.fast_checks}.")
    print("Times are processing on synthetic frames, not a camera measurement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
