"""Run the loop on a real camera.

    exact LEGO build:      webcam -> FrameGate -> ColorGridDetector -> MonitorPipeline -> engine
    plain-language plan:   webcam -> FrameGate -> vision model judges the step (PlanPipeline) -> engine

    python -m jarvis_loop.live examples/builds/flat_demo.json --calibration cal.json
    python -m jarvis_loop.live examples/builds/flat_demo.json --studs-x 16 --studs-y 16 --save-calibration cal.json
    python -m jarvis_loop.live BUILD --calibration cal.json --video session.mp4     # replay a recording
    python -m jarvis_loop.live BUILD --calibration cal.json --gemini --mic          # main model + microphone

    python -m jarvis_loop.live --plan examples/instructions/paper_airplane.json --gemini   # a generated plan
    python -m jarvis_loop.live --task "help me replace a bike inner tube" --gemini --mic    # plan it, then follow it

--plan     follow a TaskInstructions JSON file (what `python -m jarvis_instructions "..."` prints). Each step is
           judged by the vision model from a photo, so this always needs GEMINI_API_KEY and no calibration.
--task     ask the instruction model for the plan first (needs its LLM server running, see docs/instructions).
--gemini   advice comes from the main model (needs GEMINI_API_KEY, in the environment or a .env file);
           without it, or whenever the model fails, the rule-based advice is used.
--mic      what you say is transcribed (Whisper tiny) and sent to JARVIS; needs sounddevice and faster-whisper.
--board-corners "x,y x,y x,y x,y"   breadboard plans: image positions of holes a1, aN, jN, j1 (N = last column);
           turns on fast hole-level corrections (see docs/loop/README.md). --board-type picks the board
           (default: the circuit's, else breadboard_half); --save-board FILE keeps it; --board FILE reuses it.

Without --calibration, the four printed markers are looked for in the first frames
(make the sheet with: python -m jarvis_vision.preprocess sheet sheet.png --studs-x 16 --studs-y 16).

While it runs, type a line and press Enter to talk to JARVIS (works with or without --mic), or:
    c   save the current frame and its top-down view to --snapshots (to check calibration)
    n   (plans only) the step is done: move to the next one without waiting for the camera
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
             lost: Callable[[], bool] = lambda: False,
             speech: "Optional[queue.Queue[str]]" = None,
             answers: "Optional[queue.Queue]" = None) -> LoopEngine:
    """Feed frames, typed commands and transcribed speech to the engine until the build is done,
    'q' is typed, or the frames end.

    ``speech`` holds what the microphone heard. It is never read as a command, so saying
    "q" does not quit. ``answers`` holds the vision model's background answers
    (``background.queue_runner``). The queues are filled by other threads and emptied here,
    which keeps every engine call on this thread.
    """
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
            elif line.lower() == "n" and hasattr(engine.pipeline, "confirm"):
                engine.confirm_step(t)
            elif line:
                engine.on_speech(line, t)
        while speech is not None and not speech.empty():
            engine.on_speech(speech.get_nowait(), t)
        while answers is not None and not answers.empty():
            job, verdict, error = answers.get_nowait()
            engine.on_judgement(job, verdict, error, t)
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
    ap.add_argument("build", nargs="?", help="an exact build spec (examples/builds/)")
    ap.add_argument("--plan", help="follow this TaskInstructions JSON file instead of a build spec")
    ap.add_argument("--task", help="ask the instruction model to plan this request, then follow the plan")
    ap.add_argument("--check-every", type=float, default=4.0,
                    help="plans: least seconds between two looks by the vision model")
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
    ap.add_argument("--gemini", action="store_true", help="get advice from the main model (needs GEMINI_API_KEY)")
    ap.add_argument("--model", help="main model name (default: GEMINI_MODEL or gemini-3.8-flash)")
    ap.add_argument("--mic", action="store_true", help="listen to the microphone and transcribe what you say")
    ap.add_argument("--pause", type=float, default=1.5, help="seconds of silence that end a spoken sentence")
    ap.add_argument("--silence-threshold", type=float, default=20.0,
                    help="microphone loudness below this counts as silence; raise it in a noisy room")
    ap.add_argument("--board-corners", help='breadboard: image x,y of holes a1, aN, jN, j1, e.g. "102,88 530,80 538,300 98,310"')
    ap.add_argument("--board", dest="board_file", help="breadboard: a board JSON saved with --save-board")
    ap.add_argument("--no-watch", action="store_true",
                    help="plans: judge whole frames on every settle instead of what changed (jarvis_loop.scene)")
    ap.add_argument("--board-type", help="breadboard_half (default), breadboard_full or breadboard_mini")
    ap.add_argument("--save-board", help="write the board corners to this JSON file, to reuse with --board")
    args = ap.parse_args(argv)

    if sum(bool(x) for x in (args.build, args.plan, args.task)) != 1:
        print("Give exactly one of: a build file, --plan FILE, or --task TEXT.", file=sys.stderr)
        return 2

    try:
        plan = build = calibration = judge = None
        if args.task:
            print("Planning the task...")
            plan = plan_from_task(args.task)
        elif args.plan:
            plan = load_plan(args.plan)
        if plan is not None:
            fast = make_fast(args, plan)
            judge = make_judge(args.model)
            advisor = make_advisor(args.model) if args.gemini else None
            source = FrameSource(args.video if args.video else args.camera)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
        print(f"Could not start: {exc}", file=sys.stderr)
        return 2
    if plan is not None:
        return _with_microphone(args, source,
                                lambda speech: _run_plan(args, plan, judge, source, advisor, speech, fast))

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
        advisor = make_advisor(args.model) if args.gemini else None
        source = FrameSource(args.video if args.video else args.camera)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
        print(f"Could not start: {exc}", file=sys.stderr)
        return 2
    return _with_microphone(args, source, lambda speech: _run(args, build, calibration, source, advisor, speech))


def _with_microphone(args: argparse.Namespace, source: Any, run: Callable[["queue.Queue[str]"], int]) -> int:
    """Run the loop with the microphone on if asked for; always release the camera and the microphone."""
    mic = None
    try:
        speech: "queue.Queue[str]" = queue.Queue()
        if args.mic:
            print("Starting the microphone (the first run downloads the Whisper model)...")
            try:
                mic = start_microphone(speech, args.pause, args.silence_threshold)
            except RuntimeError as exc:
                print(f"Could not start the microphone: {exc}", file=sys.stderr)
                return 2
        return run(speech)
    finally:
        source.close()  # also when calibration fails or the user quits
        if mic is not None:
            mic.stop()


def load_board(args: argparse.Namespace, default_type: Optional[str] = None) -> Any:
    """The breadboard grid from --board-corners or --board, or None. Saves it with --save-board.
    Raises ValueError for bad corners or an unknown board type."""
    from .board import BoardGrid, parse_corners

    if getattr(args, "board_file", None):
        grid = BoardGrid.load(args.board_file)
    elif getattr(args, "board_corners", None):
        grid = BoardGrid.from_corners(parse_corners(args.board_corners),
                                      args.board_type or default_type or "breadboard_half")
    else:
        return None
    if getattr(args, "save_board", None):
        grid.save(args.save_board)
        print(f"Saved the board corners to {args.save_board}")
    return grid


def _load_env() -> None:
    try:
        from dotenv import load_dotenv  # optional: reads GEMINI_API_KEY from a .env file
        load_dotenv()
    except ImportError:
        pass


def load_plan(path: str) -> Any:
    from .plan import load_plan as load

    return load(path)


def plan_from_task(text: str) -> Any:
    """Ask the instruction model (jarvis_instructions) for a plan. Raises ValueError if the request
    is unusable or too vague, RuntimeError if the model cannot be reached or gives no valid plan."""
    from jarvis_instructions import generate_instructions

    from .plan import usable

    _load_env()
    try:
        from jarvis_instructions.backends import make_backend  # picks Ollama or an OpenAI-style server
    except ImportError:
        from jarvis_instructions.backends import OpenAICompatBackend as make_backend
    backend = make_backend()
    try:
        from jarvis_circuit.plan import plan_for_task  # wiring / Arduino requests get a checked circuit
        circuit_plan = plan_for_task(text, backend)
    except ValueError:
        raise
    except Exception as exc:
        print(f"(circuit designer unavailable, planning normally: {exc})", file=sys.stderr)
        circuit_plan = None
    if circuit_plan is not None:
        return usable(circuit_plan)
    return usable(generate_instructions(text, backend))


def make_judge(model: Optional[str] = None) -> Any:
    """The vision model that judges plan steps: JARVIS_JUDGE_PROVIDER (ollama, openai or gemini;
    default the main model's provider), JARVIS_JUDGE_CROP=1 to judge the labelled crop.
    Raises RuntimeError without an API key (Ollama needs none)."""
    from .providers import make_step_judge

    _load_env()
    return make_step_judge(model)


def make_fast(args: argparse.Namespace, plan: Any) -> Any:
    """The fast board check when a board was given and the plan is a breadboard circuit; otherwise the
    scene watcher (what changed in the view, for any task) unless --no-watch."""
    from .scene import SceneWatcher

    meta_circuit = (getattr(plan, "meta", None) or {}).get("circuit") or {}
    grid = load_board(args, meta_circuit.get("board") if isinstance(meta_circuit, dict) else None)
    watcher = None if getattr(args, "no_watch", False) else SceneWatcher()
    if grid is None:
        return watcher
    from .fastcheck import FastChecker

    fast = FastChecker.for_plan(plan, grid)
    if fast is None:
        print("Warning: --board given, but this plan has no breadboard circuit; the board check is off.",
              file=sys.stderr)
        return watcher
    return fast


def _run_plan(args: argparse.Namespace, plan: Any, judge: Any, source: Any,
              advisor: Any = None, speech: "Optional[queue.Queue[str]]" = None, fast: Any = None) -> int:
    import cv2

    from jarvis_vision.preprocess import FrameGate

    from .plan import PlanPipeline, plan_intro

    outputs = [ConsoleOutput(verbose=args.verbose)]
    if args.log:
        outputs.append(JsonlLog(args.log))
    from .background import queue_runner

    runner, answers = queue_runner()     # the model looks on a worker; frames keep flowing meanwhile
    pipeline = PlanPipeline(plan, judge, gate=FrameGate(still_frames=args.still_frames),
                            min_interval=args.check_every, fast=fast, runner=runner)
    engine = LoopEngine(pipeline, advisor, outputs=outputs, idle_after=args.idle_after,
                        intro=plan_intro(plan), finished_text="Task complete. Nice work!")
    shots = Path(args.snapshots)
    count = [0]

    def snapshot(frame: Any) -> str:
        shots.mkdir(parents=True, exist_ok=True)
        count[0] += 1
        raw = shots / f"frame_{count[0]:03d}.jpg"
        cv2.imwrite(str(raw), frame)
        return str(raw)

    talk = "Speak or type to talk" if args.mic else "Type to talk"
    advice = f"advice from {advisor.name}" if advisor is not None else "rule-based advice"
    print(f"Task: {plan.title} ({len(plan.steps)} steps; steps judged by {judge.name}; {advice}).\n"
          f"{talk}, 'n' when a step is done but JARVIS has not noticed, 'c' for a snapshot, 'q' to quit.\n")
    run_live(engine, source.frames(), _stdin_lines(), snapshot, lost=lambda: source.lost, speech=speech,
             answers=answers)
    return 0


def make_advisor(model: Optional[str] = None) -> Any:
    """The main model as an advisor. Reads a .env file if python-dotenv is installed.
    Raises RuntimeError without an API key."""
    _load_env()
    from .model import GeminiAdvisor

    return GeminiAdvisor(model)


def start_microphone(speech: "queue.Queue[str]", pause: float = 1.5, silence_threshold: float = 20.0) -> Any:
    """Start transcribing the microphone into ``speech``. Raises RuntimeError if it cannot start."""
    from jarvis_vision.audio_narration import AudioNarration

    mic = AudioNarration(output_path=None, pause_duration=pause, silence_threshold=silence_threshold)
    mic.set_callback(speech.put)
    mic.start()
    return mic


def _run(args: argparse.Namespace, build: BuildSpec, calibration: Any, source: Any,
         advisor: Any = None, speech: "Optional[queue.Queue[str]]" = None) -> int:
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
        engine = LoopEngine(pipeline, advisor, outputs=outputs, gate=FrameGate(still_frames=args.still_frames),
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

    talk = "Speak or type to talk" if args.mic else "Type to talk"
    advice = f"advice from {advisor.name}" if advisor is not None else "rule-based advice"
    print(f"Build: {build.name} ({advice}). {talk}, 'c' for a snapshot, 'q' to quit.\n")
    run_live(engine, frames, _stdin_lines(), snapshot, lost=lambda: source.lost, speech=speech)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
