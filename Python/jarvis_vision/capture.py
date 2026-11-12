"""Capture a labeled photo dataset of a real build with a webcam.

    python3 -m jarvis_vision.capture run build.json --out captures/my_build --calibration cal.json
    python3 -m jarvis_vision.capture run build.json --out captures/my_build --studs-x 16 --studs-y 12
    python3 -m jarvis_vision.capture redetect captures/my_build [--tuned-colors]
    python3 -m jarvis_vision.eval captures/my_build/cases.jsonl

``run`` reads the build spec, tells you what to do (each step, then deliberate
mistakes from ``mistakes.py`` and how to undo them) and takes the photo itself
when the table settles (``preprocess.FrameGate``). Type ``s`` + Enter to skip a
shot, ``q`` + Enter to stop; everything captured so far is kept. Without
``--calibration`` it calibrates from the four printed markers in the first frames.

A session folder holds:
  photos/             one image per shot
  cases.jsonl         eval cases: true label from the build spec + the detector's scene
  build.json, calibration.json, session.json
  color_samples.json  real BGR stud colors per color name, from correct shots

``redetect`` re-runs the detector on the saved photos (after improving it) and
rewrites the scenes; ``--tuned-colors`` uses ``color_samples.json`` for the
palette. Tuning and scoring on the same photos is optimistic: capture a second
session to score honestly.

Needs numpy and opencv-python-headless.
"""
from __future__ import annotations

import json
import queue
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .colors import ColorClassifier, default_palette, stud_cell_colors
from .detectors.color_grid import ColorGridDetector
from .mistakes import MISTAKES, Shot, footprint, plan_shots
from .models import BuildSpec, Entity
from .preprocess import BoardCalibration, FrameGate

MAX_BACKGROUND_SAMPLES = 40
HEADER = ("# Captured with jarvis_vision.capture. Labels come from the build spec and the mistake asked for;\n"
          "# scenes come from the detector. Score: python3 -m jarvis_vision.eval <this file>\n")


class CaptureSession:
    def __init__(
        self,
        build: BuildSpec,
        out_dir: str,
        calibration: Optional[BoardCalibration] = None,
        studs: Optional[Tuple[int, int]] = None,
        mistakes: Sequence[str] = MISTAKES,
        background: str = "green",
        gate: Optional[FrameGate] = None,
        say: Callable[[str], None] = print,
        image_ext: str = ".jpg",
    ) -> None:
        self.out = Path(out_dir)
        if (self.out / "cases.jsonl").exists():
            raise FileExistsError(f"{self.out} already has a session; choose a new --out folder")
        if calibration is None and studs is None:
            raise ValueError("give a calibration, or the baseplate size in studs to calibrate from markers")
        self.build = build
        self.calibration = calibration
        self.studs = studs or (calibration.studs_x, calibration.studs_y)
        self.shots: List[Shot] = plan_shots(build, mistakes, self.studs)
        self.background = background
        self.gate = gate or FrameGate(still_frames=15)
        self.say = say
        self.image_ext = image_ext
        self.samples: Dict[str, List[List[int]]] = {}
        self.captured: List[str] = []
        self.detector: Optional[ColorGridDetector] = None

    def run(self, frames: Iterable[np.ndarray], commands: Optional["queue.Queue[str]"] = None) -> List[str]:
        """Go through every shot; returns the ids of the shots captured."""
        frames = iter(frames)
        (self.out / "photos").mkdir(parents=True, exist_ok=True)
        (self.out / "build.json").write_text(json.dumps(self.build.to_dict(), indent=2))
        (self.out / "session.json").write_text(json.dumps({"background": self.background}, indent=2))
        with open(self.out / "cases.jsonl", "w") as cases:
            cases.write(HEADER)
            try:
                if self.calibration is None and not self._calibrate(frames):
                    self.say("Could not find the four markers; stopping.")
                    return self.captured
                (self.out / "calibration.json").write_text(json.dumps(self.calibration.to_dict(), indent=2))
                self.detector = ColorGridDetector(self.calibration, self.background)
                for n, shot in enumerate(self.shots):
                    self.say(f"[{n + 1}/{len(self.shots)}] {shot.instruction}")
                    if n > 0:
                        self.gate.disarm()
                    kind, frame = self._wait(frames, commands)
                    if kind == "end":
                        self.say("Camera stopped.")
                        break
                    if kind == "quit":
                        break
                    if kind == "skip":
                        self.say("  skipped")
                        continue
                    self._save(shot, frame, cases)
            finally:
                (self.out / "color_samples.json").write_text(json.dumps(self.samples))
        return self.captured

    def _calibrate(self, frames: Iterator[np.ndarray]) -> bool:
        self.say("Looking for the four markers around the baseplate...")
        for frame in frames:
            try:
                self.calibration = BoardCalibration.from_markers(frame, *self.studs)
                self.say("  calibrated")
                return True
            except ValueError:
                continue
        return False

    def _wait(self, frames: Iterator[np.ndarray],
              commands: Optional["queue.Queue[str]"]) -> Tuple[str, Optional[np.ndarray]]:
        for frame in frames:
            if commands is not None:
                try:
                    cmd = commands.get_nowait().strip().lower()
                except queue.Empty:
                    cmd = ""
                if cmd in ("s", "skip"):
                    return "skip", None
                if cmd in ("q", "quit"):
                    return "quit", None
            if self.gate.update(frame):
                return "frame", frame
        return "end", None

    def _save(self, shot: Shot, frame: np.ndarray, cases) -> None:
        name = f"{shot.shot_id}{self.image_ext}"
        cv2.imwrite(str(self.out / "photos" / name), frame)
        scene = self.detector.detect(frame, float(len(self.captured))).to_dict()
        for case in shot.cases:
            cases.write(json.dumps({
                "id": shot.shot_id + case.suffix,
                "build": "build.json",
                "step": case.step,
                "image": f"photos/{name}",
                "scene": scene,
                "label": {"status": case.status, "error_types": case.error_types},
            }) + "\n")
        cases.flush()
        if shot.collect_colors:
            self._collect(frame, shot.scene)
        self.captured.append(shot.shot_id)
        self.say(f"  saved {name}")

    def _collect(self, frame: np.ndarray, scene: List[Entity]) -> None:
        """Sample real stud colors where the build spec says which color is on top."""
        cal = self.calibration
        cells = stud_cell_colors(cal.rectify(frame), cal.studs_x, cal.studs_y, cal.px_per_stud)
        top = np.full((cal.studs_y, cal.studs_x), None, dtype=object)
        for e in sorted(scene, key=lambda e: e.location[2] if len(e.location) > 2 else 0):
            fp = footprint(e)
            if fp is None:
                continue
            x, y, w, h = fp
            top[max(y, 0):y + h, max(x, 0):x + w] = e.attributes.get("color") or "?"
        empty = []
        for y in range(cal.studs_y):
            for x in range(cal.studs_x):
                pixel = [int(round(v)) for v in cells[y, x]]
                if top[y, x] is None:
                    empty.append(pixel)
                elif top[y, x] != "?":
                    self.samples.setdefault(top[y, x], []).append(pixel)
        step = max(1, len(empty) // MAX_BACKGROUND_SAMPLES)
        self.samples.setdefault(self.background, []).extend(empty[::step][:MAX_BACKGROUND_SAMPLES])


def tuned_classifier(samples_path: Path) -> ColorClassifier:
    """Default palette with every sampled color replaced by its real, measured value."""
    samples = json.loads(Path(samples_path).read_text())
    return ColorClassifier.from_samples({k: v for k, v in samples.items() if v}, base=default_palette())


def redetect(session_dir: str, tuned_colors: bool = False) -> int:
    """Re-run the detector on a session's photos and rewrite the scenes; returns how many cases changed."""
    d = Path(session_dir)
    cal = BoardCalibration.from_dict(json.loads((d / "calibration.json").read_text()))
    background = json.loads((d / "session.json").read_text()).get("background", "green")
    classifier = tuned_classifier(d / "color_samples.json") if tuned_colors else None
    detector = ColorGridDetector(cal, background, classifier=classifier)
    scenes: Dict[str, dict] = {}
    lines, changed = [], 0
    for line in (d / "cases.jsonl").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            lines.append(line)
            continue
        case = json.loads(line)
        image = case.get("image")
        if image:
            if image not in scenes:
                timestamp = float((case.get("scene") or {}).get("timestamp", 0.0))
                scenes[image] = detector.detect(str(d / image), timestamp).to_dict()
            if case.get("scene") != scenes[image]:
                changed += 1
            case["scene"] = scenes[image]
        lines.append(json.dumps(case))
    (d / "cases.jsonl").write_text("\n".join(lines) + "\n")
    return changed


def _camera_frames(index: int) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"could not open camera {index}")
    return _read_frames(cap)


def _read_frames(cap) -> Iterator[np.ndarray]:
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def _stdin_commands() -> "queue.Queue[str]":
    q: "queue.Queue[str]" = queue.Queue()

    def read() -> None:
        for line in sys.stdin:
            q.put(line)

    threading.Thread(target=read, daemon=True).start()
    return q


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Capture a labeled photo dataset of a build.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="capture a session with a webcam")
    r.add_argument("build")
    r.add_argument("--out", required=True, help="new folder for this session")
    r.add_argument("--calibration", help="JSON from: python3 -m jarvis_vision.preprocess calibrate")
    r.add_argument("--studs-x", type=int, help="baseplate width in studs (to calibrate from markers)")
    r.add_argument("--studs-y", type=int, help="baseplate height in studs")
    r.add_argument("--camera", type=int, default=0)
    r.add_argument("--mistakes", default=",".join(MISTAKES), help=f"comma list from {','.join(MISTAKES)}; '' for none")
    r.add_argument("--background", default="green", help="baseplate color name")
    r.add_argument("--still-frames", type=int, default=15, help="frames the table must be still before a photo")
    d = sub.add_parser("redetect", help="re-run the detector on a session's photos")
    d.add_argument("session")
    d.add_argument("--tuned-colors", action="store_true", help="use the session's measured colors")
    args = ap.parse_args(argv)

    if args.cmd == "redetect":
        print(f"Updated {redetect(args.session, args.tuned_colors)} case(s).")
        return 0

    calibration = None
    if args.calibration:
        calibration = BoardCalibration.from_dict(json.loads(Path(args.calibration).read_text()))
    elif not (args.studs_x and args.studs_y):
        print("Give --calibration, or --studs-x and --studs-y to calibrate from the markers.", file=sys.stderr)
        return 2
    build = BuildSpec.from_dict(json.loads(Path(args.build).read_text()))
    mistakes = [m for m in args.mistakes.split(",") if m]
    try:
        session = CaptureSession(build, args.out, calibration, (args.studs_x, args.studs_y) if not calibration else None,
                                 mistakes, args.background, FrameGate(still_frames=args.still_frames))
        frames = _camera_frames(args.camera)
    except (ValueError, FileExistsError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 2
    print(f"{len(session.shots)} shots planned. Photos are taken when the table is still and your hand is out "
          "of view.\nType s + Enter to skip a shot, q + Enter to stop.\n")
    captured = session.run(frames, _stdin_commands())
    print(f"\nCaptured {len(captured)} of {len(session.shots)} shots in {args.out}.")
    print(f"Score them: python3 -m jarvis_vision.eval {Path(args.out) / 'cases.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
