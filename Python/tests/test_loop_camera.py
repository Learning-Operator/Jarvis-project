import io
import json
import queue
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

try:
    import cv2
    import numpy as np

    from jarvis_loop.camera import FrameSource
    from jarvis_loop.live import calibrate, main as live_main, run_live, unsupported
    from jarvis_vision.colors import LEGO_COLORS, hex_to_rgb
    from jarvis_vision.detectors.color_grid import ColorGridDetector
    from jarvis_vision.preprocess import BoardCalibration, FrameGate, marker_sheet
except ImportError:
    cv2 = None

from jarvis_loop import LoopEngine
from jarvis_vision.models import BuildSpec
from jarvis_vision.pipeline import MonitorPipeline
from jarvis_vision.verifier import verify

ROOT = Path(__file__).resolve().parent.parent
SX, SY, PPS = 16, 12, 20
PHOTO_CORNERS = [(120, 80), (540, 100), (560, 420), (100, 400)]
FLAT = BuildSpec.from_dict(json.loads((ROOT / "examples/builds/flat_demo.json").read_text()))


def bgr(name):
    r, g, b = hex_to_rgb(LEGO_COLORS[name])
    return (b, g, r)


def render_board(parts):
    """Top-down green plate with colored parts (color, x, y, w, h in studs) and lighter studs."""
    img = np.zeros((SY * PPS, SX * PPS, 3), dtype=np.uint8)
    img[:] = bgr("green")
    for color, x, y, w, h in parts:
        img[y * PPS:(y + h) * PPS, x * PPS:(x + w) * PPS] = bgr(color)
    for j in range(SY):
        for i in range(SX):
            c = tuple(min(255, int(v) + 12) for v in img[j * PPS + PPS // 2, i * PPS + PPS // 2])
            cv2.circle(img, (i * PPS + PPS // 2, j * PPS + PPS // 2), int(PPS * 0.3), c, -1)
    return img


def photograph(flat, size=(640, 480)):
    """The flat image as a webcam would see it: tilted, on a gray table."""
    h, w = flat.shape[:2]
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(PHOTO_CORNERS))
    photo = np.full((size[1], size[0], 3), 90, dtype=np.uint8)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, size) > 0
    photo[mask] = cv2.warpPerspective(flat, m, size)[mask]
    return photo


def parts(step, mistake=False):
    """flat_demo laid out through ``step``; with ``mistake`` the last brick is the wrong color."""
    layout = [("red", 2, 2, 4, 2), ("blue", 9, 2, 2, 4), ("yellow", 3, 8, 2, 2)][:step]
    if mistake:
        layout[-1] = ("yellow",) + layout[-1][1:]
    return layout


def with_hand(photo):
    """A dark blob over the board, like a hand reaching in to place a brick."""
    out = photo.copy()
    cv2.rectangle(out, (250, 150), (420, 330), (40, 60, 90), -1)
    return out


def camera_view(boards, repeat=8):
    """Photos as a camera sees a build: each board held still, with a hand passing between boards.

    The hand matters: FrameGate measures motion in grayscale, and a red brick on a green
    plate has almost the same brightness, so a brick appearing without a hand would not count.
    """
    out = []
    for n, board in enumerate(boards):
        photo = photograph(render_board(board))
        if n:
            out += [with_hand(photo)] * 2
        out += [photo] * repeat
    return out


def frames_for(boards, repeat=8):
    return [((i + 1) / 30, photo) for i, photo in enumerate(camera_view(boards, repeat))]


def live_engine(stable_frames=1, **kw):
    detector = ColorGridDetector(BoardCalibration(PHOTO_CORNERS, SX, SY, PPS))
    events = []
    pipeline = MonitorPipeline(detector, FLAT, stable_frames=stable_frames)
    engine = LoopEngine(pipeline, outputs=[events.append], gate=FrameGate(still_frames=5), **kw)
    return engine, events


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class FlatDemoTests(unittest.TestCase):
    def test_detector_sees_every_step_as_correct(self):
        detector = ColorGridDetector(BoardCalibration(PHOTO_CORNERS, SX, SY, PPS))
        for step in (1, 2, 3):
            scene = detector.detect(photograph(render_board(parts(step))), 0.0)
            self.assertEqual(verify(scene, FLAT, step).status.value, "correct", f"step {step}")

    def test_detector_catches_the_mistake(self):
        detector = ColorGridDetector(BoardCalibration(PHOTO_CORNERS, SX, SY, PPS))
        scene = detector.detect(photograph(render_board(parts(2, mistake=True))), 0.0)
        result = verify(scene, FLAT, 2)
        self.assertEqual(result.status.value, "incorrect")
        self.assertEqual(result.errors[0].error_type.value, "wrong_attribute")


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class LiveLoopTests(unittest.TestCase):
    def test_whole_build_through_camera_gate_and_detector(self):
        engine, events = live_engine()
        boards = [parts(0), parts(1), parts(2, mistake=True), parts(1), parts(2), parts(3)]
        run_live(engine, frames_for(boards))
        self.assertTrue(engine.finished)
        self.assertEqual([e.step for e in events if e.kind == "step"], [1, 2, 3])
        advice = [e for e in events if e.kind == "advice"]
        self.assertIn("expected blue, found yellow", advice[0].text)
        self.assertEqual(events[-1].kind, "finished")

    def test_gate_plus_default_smoothing_would_never_report(self):
        engine, events = live_engine(stable_frames=3)
        run_live(engine, frames_for([parts(1), parts(2), parts(3)]))
        self.assertEqual([e.kind for e in events], ["step"])

    def test_moving_frames_are_never_checked(self):
        engine, events = live_engine()
        board = photograph(render_board(parts(1)))
        moving = []
        for i in range(30):
            frame = board.copy()
            x = 100 + 15 * i  # a hand sweeping across the board
            cv2.rectangle(frame, (x, 150), (x + 120, 330), (40, 60, 90), -1)
            moving.append((i / 30, frame))
        run_live(engine, moving)
        self.assertEqual([e.kind for e in events], ["step"])


class FakeCapture:
    def __init__(self, reads, opened=True, fps=0):
        self.reads, self.opened, self.fps, self.released = list(reads), opened, fps, False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return self.fps

    def read(self):
        return self.reads.pop(0) if self.reads else (False, None)

    def release(self):
        self.released = True


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class FrameSourceTests(unittest.TestCase):
    def test_camera_uses_the_clock_and_survives_a_dropped_frame(self):
        cap = FakeCapture([(True, "a"), (False, None), (True, "b")])
        times = iter([10.0, 10.5])
        source = FrameSource(0, max_failures=3, clock=lambda: next(times), open_capture=lambda s: cap)
        self.assertEqual(list(source.frames())[:2], [(0.0, "a"), (0.5, "b")])

    def test_camera_is_lost_after_repeated_failures(self):
        cap = FakeCapture([(True, "a")])
        waits = []
        source = FrameSource(0, max_failures=3, clock=lambda: 0.0, retry_delay=0.5, sleep=waits.append,
                             open_capture=lambda s: cap)
        self.assertEqual(len(list(source.frames())), 1)
        self.assertTrue(source.lost)
        self.assertTrue(cap.released)
        self.assertEqual(waits, [0.5, 0.5])  # failed reads are spaced out, not spun through

    def test_close_releases_a_camera_that_was_never_read(self):
        cap = FakeCapture([(True, "a")])
        FrameSource(0, open_capture=lambda s: cap).close()
        self.assertTrue(cap.released)

    def test_video_file_ends_without_being_lost_and_uses_its_fps(self):
        cap = FakeCapture([(True, "a"), (True, "b"), (True, "c")], fps=10)
        source = FrameSource("clip.mp4", open_capture=lambda s: cap)
        self.assertEqual([t for t, _ in source.frames()], [0.0, 0.1, 0.2])
        self.assertFalse(source.lost)

    def test_unopenable_source_raises(self):
        with self.assertRaises(RuntimeError):
            FrameSource(3, open_capture=lambda s: FakeCapture([], opened=False))

    def test_real_video_file_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "clip.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, (64, 48))
            if not writer.isOpened():
                self.skipTest("this OpenCV build cannot write video")
            for _ in range(6):
                writer.write(np.zeros((48, 64, 3), np.uint8))
            writer.release()
            frames = list(FrameSource(path).frames())
        self.assertEqual(len(frames), 6)
        self.assertAlmostEqual(frames[-1][0], 5 / 15, places=3)


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class RunLiveTests(unittest.TestCase):
    def setUp(self):
        self.engine, self.events = live_engine()
        self.frames = frames_for([parts(0)], repeat=3)

    def commands(self, *lines):
        q = queue.Queue()
        for line in lines:
            q.put(line)
        return q

    def test_typed_lines_become_speech(self):
        run_live(self.engine, self.frames, self.commands("is this right?\n"))
        self.assertIn(("user", "is this right?"), [(e.kind, e.text) for e in self.events])

    def test_q_quits_before_any_frame_is_checked(self):
        run_live(self.engine, frames_for([parts(1)]), self.commands("q"))
        self.assertEqual([e.kind for e in self.events], ["step"])

    def test_c_takes_a_snapshot(self):
        taken = []
        with redirect_stdout(io.StringIO()):
            run_live(self.engine, self.frames, self.commands("c"), snapshot=lambda f: taken.append(f) or "x.jpg")
        self.assertEqual(len(taken), 1)
        self.assertNotIn("user", [e.kind for e in self.events])

    def test_c_without_a_snapshot_function_is_not_speech(self):
        run_live(self.engine, self.frames, self.commands("c"))
        self.assertNotIn("user", [e.kind for e in self.events])

    def test_what_the_microphone_heard_is_speech_never_a_command(self):
        speech = self.commands("is this right?", "q")
        run_live(self.engine, self.frames, speech=speech)
        self.assertEqual([e.text for e in self.events if e.kind == "user"], ["is this right?", "q"])

    def test_lost_camera_is_reported(self):
        run_live(self.engine, self.frames, lost=lambda: True)
        self.assertEqual(self.events[-1].kind, "warning")
        self.assertIn("camera", self.events[-1].text)

    def test_frames_ending_normally_is_not_a_warning(self):
        run_live(self.engine, self.frames)
        self.assertNotIn("warning", [e.kind for e in self.events])


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class CalibrateTests(unittest.TestCase):
    def test_finds_the_markers(self):
        sheet = marker_sheet(SX, SY, PPS)
        frames = [(0.0, np.zeros((480, 640, 3), np.uint8)), (0.1, sheet)]
        cal = calibrate(frames, SX, SY)
        self.assertIsNotNone(cal)
        self.assertEqual((cal.studs_x, cal.studs_y), (SX, SY))

    def test_gives_up_after_max_frames(self):
        blank = np.zeros((480, 640, 3), np.uint8)
        sheet = marker_sheet(SX, SY, PPS)
        frames = [(0.0, blank)] * 3 + [(1.0, sheet)]
        self.assertIsNone(calibrate(frames, SX, SY, max_frames=3))


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class MainTests(unittest.TestCase):
    def test_runs_a_recorded_video_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = str(Path(tmp) / "session.avi")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
            if not writer.isOpened():
                self.skipTest("this OpenCV build cannot write video")
            for photo in camera_view([parts(0), parts(1), parts(2), parts(3)], repeat=10):
                writer.write(photo)
            writer.release()
            cal = Path(tmp) / "cal.json"
            cal.write_text(json.dumps(BoardCalibration(PHOTO_CORNERS, SX, SY, PPS).to_dict()))
            log = Path(tmp) / "loop.jsonl"
            with mock.patch("jarvis_loop.live._stdin_lines", return_value=queue.Queue()), \
                    redirect_stdout(io.StringIO()) as out:
                code = live_main([str(ROOT / "examples/builds/flat_demo.json"), "--video", video,
                                  "--calibration", str(cal), "--log", str(log)])
            self.assertEqual(code, 0)
            self.assertIn("Build complete", out.getvalue())
            kinds = [json.loads(line)["kind"] for line in log.read_text().splitlines()]
        self.assertEqual(kinds.count("step"), 3)

    def test_camera_is_released_when_the_user_quits(self):
        cap = FakeCapture([(True, photograph(render_board(parts(0))))] * 5)
        commands = queue.Queue()
        commands.put("q")
        with tempfile.TemporaryDirectory() as tmp:
            cal = Path(tmp) / "cal.json"
            cal.write_text(json.dumps(BoardCalibration(PHOTO_CORNERS, SX, SY, PPS).to_dict()))
            with mock.patch("jarvis_loop.live._stdin_lines", return_value=commands),                     mock.patch("jarvis_loop.camera.FrameSource",
                               side_effect=lambda source: FrameSource(source, open_capture=lambda s: cap)),                     redirect_stdout(io.StringIO()):
                self.assertEqual(live_main([str(ROOT / "examples/builds/flat_demo.json"),
                                            "--calibration", str(cal)]), 0)
        self.assertTrue(cap.released)

    def run_main(self, *extra, speech=(), microphone_error=None, frames=5):
        """live.main on a fake camera showing the empty plate; returns (exit code, stdout, stderr)."""
        self.cap = FakeCapture([(True, photograph(render_board(parts(0))))] * frames)
        self.mics = []

        def fake_microphone(queue_, pause, threshold):
            if microphone_error:
                raise microphone_error
            for line in speech:
                queue_.put(line)
            self.mics.append(mock.Mock())
            return self.mics[-1]

        with tempfile.TemporaryDirectory() as tmp:
            cal = Path(tmp) / "cal.json"
            cal.write_text(json.dumps(BoardCalibration(PHOTO_CORNERS, SX, SY, PPS).to_dict()))
            with mock.patch("jarvis_loop.live._stdin_lines", return_value=queue.Queue()), \
                    mock.patch("jarvis_loop.live.start_microphone", side_effect=fake_microphone), \
                    mock.patch("jarvis_loop.camera.FrameSource",
                               side_effect=lambda source: FrameSource(source, open_capture=lambda s: self.cap)), \
                    redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                code = live_main([str(ROOT / "examples/builds/flat_demo.json"), "--calibration", str(cal), *extra])
        return code, out.getvalue(), err.getvalue()

    def test_mic_feeds_speech_to_jarvis_and_is_stopped_at_the_end(self):
        code, out, _ = self.run_main("--mic", speech=["what do I do first?"])
        self.assertEqual(code, 0)
        self.assertIn("Speak or type to talk", out)
        self.assertIn("YOU:    what do I do first?", out)
        self.assertIn("Step 1: Lay the red 2x4 brick", out)
        self.mics[0].stop.assert_called_once()

    def test_gemini_advisor_answers_in_the_live_loop(self):
        class Client:
            model = "gemini-test"

            def complete(self, prompt, temperature=0.8):
                return json.dumps({"feedback": "Start with the red brick."})

        from jarvis_loop.model import GeminiAdvisor
        with mock.patch("jarvis_loop.live.make_advisor", return_value=GeminiAdvisor(client=Client())):
            code, out, _ = self.run_main("--gemini", "--mic", speech=["what now?"])
        self.assertEqual(code, 0)
        self.assertIn("advice from gemini-test", out)
        self.assertIn("Start with the red brick.   [speech, gemini-test]", out)

    def test_gemini_without_a_key_does_not_start(self):
        with mock.patch("jarvis_loop.live.make_advisor",
                        side_effect=RuntimeError("GEMINI_API_KEY environment variable is not set.")):
            code, _, err = self.run_main("--gemini")
        self.assertEqual(code, 2)
        self.assertIn("GEMINI_API_KEY", err)

    def test_microphone_that_cannot_start_is_reported(self):
        code, _, err = self.run_main("--mic", microphone_error=RuntimeError("no input device"))
        self.assertEqual(code, 2)
        self.assertIn("Could not start the microphone: no input device", err)
        self.assertTrue(self.cap.released)

    def test_builds_the_camera_cannot_follow(self):
        def build(name):
            return BuildSpec.from_dict(json.loads((ROOT / f"examples/builds/{name}.json").read_text()))

        self.assertEqual(unsupported(FLAT), (None, None))
        self.assertIn("generic", unsupported(build("led_circuit"))[0])
        error, warning = unsupported(build("tiny_tower"))
        self.assertIsNone(error)
        self.assertIn("step(s) 2, 3", warning)
        with redirect_stderr(io.StringIO()) as err:
            code = live_main([str(ROOT / "examples/builds/led_circuit.json"), "--studs-x", "16", "--studs-y", "12"])
        self.assertEqual(code, 2)
        self.assertIn("only sees LEGO builds", err.getvalue())

    def test_needs_a_calibration_or_board_size(self):
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(live_main([str(ROOT / "examples/builds/flat_demo.json")]), 2)
        self.assertIn("--calibration", err.getvalue())

    def test_bad_video_path(self):
        with redirect_stderr(io.StringIO()) as err:
            code = live_main([str(ROOT / "examples/builds/flat_demo.json"), "--video", "nope.avi",
                              "--studs-x", "16", "--studs-y", "12"])
        self.assertEqual(code, 2)
        self.assertIn("could not open video", err.getvalue())


if __name__ == "__main__":
    unittest.main()
