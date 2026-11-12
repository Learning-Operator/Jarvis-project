"""Run the loop on a real camera: webcam -> FrameGate -> ColorGridDetector -> MonitorPipeline -> engine.

    python -m jarvis_loop.live examples/builds/flat_demo.json --calibration cal.json
    python -m jarvis_loop.live examples/builds/flat_demo.json --studs-x 16 --studs-y 16 --save-calibration cal.json
    python -m jarvis_loop.live BUILD --calibration cal.json --video session.mp4     # replay a recording

Without --calibration, the four printed markers are looked for in the first frames
(make the sheet with: python -m jarvis_vision.preprocess sheet sheet.png --studs-x 16 --studs-y 16).

While it runs, type a line and press Enter to talk to JARVIS (stands in for the mic), or:
    c   save the current frame and its top-down view to --snapshots (to check calibration)
    q   quit

The color-grid detector sees flat builds only: nothing stacked.
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Tuple

from jarvis_vision.models import BuildSpec
from jarvis_vision.pipeline import MonitorPipeline

from .engine import LoopEngine
from .outputs import ConsoleOutput, JsonlLog

CALIBRATION_FRAMES = 150  # about 5 s at 30 fps


def calibrate(frames: Iterable[Tuple[float, Any]], studs_x: int, studs_y: int,
              max_frames: int = CALIBRATION_FRAMES):
    """Calibration from the first frame (of ``max_frames``) where all four markers are visible."""
    from jarvis_vision.preprocess import BoardCalibration

    for n, (_t, frame) in enumerate(frames):
        if n >= max_frames:
            break
        try:
            return BoardCalibration.from_markers(frame, studs_x, studs_y)
        except ValueError:
            continue
    return None


def run_live(engine: LoopEngine, frames: Iterable[Tuple[float, Any]],
             commands: "Optional[queue.Queue[str]]" = None,
             snapshot: Optional[Callable[[Any], str]] = None,
             lost: Callable[[], bool] = lambda: False) -> LoopEngine:
    """Feed frames and typed commands to the engine until the build is done, 'q', or the frames end."""
    t, frame = 0.0, None
    engine.start(t)
    for t, frame in frames:
        while commands is not None and not commands.empty():
            line = commands.get_nowait().strip()
            if line.lower() == "q":
                return engine
            if line.lower() == "c":
                if snapshot is not None:
                    print(f"saved {snapshot(frame)}")
            elif line:
                engine.on_speech(line, t)
        engine.on_frame(frame, t)
        engine.tick(t)
        if engine.finished:
            return engine
    if lost():
        engine.on_camera_lost(t)
    return engine


def unsupported(build: BuildSpec) -> Tuple[Optional[str], Optional[str]]:
    """(error, warning) for a build the top-down color-grid detector cannot follow."""
    if build.domain != "lego":
        return f"the camera detector only sees LEGO builds, and this build is {build.domain!r}", None
    stacked = [s.index for s in build.steps if any(len(e.location) > 2 and e.location[2] for e in s.adds)]
    if stacked:
        return None, (f"step(s) {', '.join(map(str, stacked))} stack parts on top of others; the camera "
                      "detector sees flat builds only, so those steps will not be recognised")
    return None, None


def _stdin_lines() -> "queue.Queue[str]":
    q: "queue.Queue[str]" = queue.Queue()

    def read() -> None:
        for line in sys.stdin:
            q.put(line)

    threading.Thread(target=read, daemon=True).start()
    return q


def main(argv: Optional[List[str]] = None) -> int:
    from jarvis_vision.preprocess import BoardCalibration

    from .camera import FrameSource

    ap = argparse.ArgumentParser(description="Run JARVIS on a live camera (or a recorded video).")
    ap.add_argument("build")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="read this video file instead of the camera")
    ap.add_argument("--calibration", help="JSON from: python -m jarvis_vision.preprocess calibrate")
    ap.add_argument("--studs-x", type=int, help="baseplate width in studs (to calibrate from markers)")
    ap.add_argument("--studs-y", type=int, help="baseplate height in studs")
    ap.add_argument("--save-calibration", help="write the marker calibration here, to reuse next time")
    ap.add_argument("--background", default="green", help="baseplate color name")
    ap.add_argument("--still-frames", type=int, default=5, help="frames the table must be still before a check")
    ap.add_argument("--idle-after", type=float, default=30.0)
    ap.add_argument("--snapshots", default="snapshots", help="folder for 'c' snapshots")
    ap.add_argument("--log", help="also write every event to this JSON-lines file")
    ap.add_argument("--verbose", action="store_true", help="also print vision status changes")
    args = ap.parse_args(argv)

    try:
        build = BuildSpec.from_dict(json.loads(Path(args.build).read_text(encoding="utf-8")))
        error, warning = unsupported(build)
        if error:
            raise ValueError(error)
        if warning:
            print(f"Warning: {warning}.", file=sys.stderr)
        calibration = None
        if args.calibration:
            calibration = BoardCalibration.from_dict(
                json.loads(Path(args.calibration).read_text(encoding="utf-8")))
        elif not (args.studs_x and args.studs_y):
            print("Give --calibration, or --studs-x and --studs-y to calibrate from the markers.", file=sys.stderr)
            return 2
        source = FrameSource(args.video if args.video else args.camera)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
        print(f"Could not start: {exc}", file=sys.stderr)
        return 2
    try:
        return _run(args, build, calibration, source)
    finally:
        source.close()  # also when calibration fails or the user quits


def _run(args: argparse.Namespace, build: BuildSpec, calibration: Any, source: Any) -> int:
    import cv2

    from jarvis_vision.detectors.color_grid import ColorGridDetector
    from jarvis_vision.preprocess import FrameGate

    frames = source.frames()
    if calibration is None:
        print("Looking for the four markers around the baseplate...")
        calibration = calibrate(frames, args.studs_x, args.studs_y)
        if calibration is None:
            print("Could not find all four markers. Check lighting and that the sheet is fully in view.",
                  file=sys.stderr)
            return 2
        print("Calibrated.")
        if args.save_calibration:
            Path(args.save_calibration).write_text(json.dumps(calibration.to_dict(), indent=2),
                                                   encoding="utf-8")
            print(f"Saved calibration to {args.save_calibration}")

    outputs = [ConsoleOutput(verbose=args.verbose)]
    if args.log:
        outputs.append(JsonlLog(args.log))
    try:
        detector = ColorGridDetector(calibration, args.background)
        # FrameGate passes one frame per settle, so the pipeline must not wait for repeats.
        pipeline = MonitorPipeline(detector, build, stable_frames=1)
        engine = LoopEngine(pipeline, outputs=outputs, gate=FrameGate(still_frames=args.still_frames),
                            idle_after=args.idle_after)
    except ValueError as exc:
        print(f"Could not start: {exc}", file=sys.stderr)
        return 2

    shots = Path(args.snapshots)
    count = [0]

    def snapshot(frame: Any) -> str:
        shots.mkdir(parents=True, exist_ok=True)
        count[0] += 1
        raw = shots / f"frame_{count[0]:03d}.jpg"
        cv2.imwrite(str(raw), frame)
        cv2.imwrite(str(shots / f"frame_{count[0]:03d}_topdown.jpg"), calibration.rectify(frame))
        return str(raw)

    print(f"Build: {build.name}. Type to talk, 'c' for a snapshot, 'q' to quit.\n")
    run_live(engine, frames, _stdin_lines(), snapshot, lost=lambda: source.lost)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
