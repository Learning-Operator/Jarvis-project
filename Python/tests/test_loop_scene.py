"""What changed in the camera view (jarvis_loop.scene) and how it reaches the judge and the user."""
import io
import unittest
from pathlib import Path
from unittest import mock

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

from jarvis_vision.models import Status

PLANS = Path(__file__).resolve().parent.parent / "examples" / "instructions"


def table(w=640, h=480, seed=3):
    """A plain wooden-ish table with a little texture, the same every time."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (120, 150, 185)
    noise = rng.integers(-6, 7, (h, w, 1))
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


def with_parts(parts, light=0, seed=3):
    """parts: [(x, y, w, h, (b, g, r))] rectangles on the table; ``light`` shifts the brightness."""
    img = table(seed=seed)
    for x, y, w, h, color in parts:
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    return np.clip(img.astype(int) + light, 0, 255).astype(np.uint8)


RED = (40, 40, 200)
BLUE = (200, 80, 40)
PLACED = (100, 100, 80, 40, BLUE)                 # a part from step 1, already in place


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class WatcherTests(unittest.TestCase):
    def setUp(self):
        from jarvis_loop.scene import SceneWatcher
        self.w = SceneWatcher()
        self.w.check(with_parts([PLACED]), 1)       # the step's starting picture

    def test_nothing_changed_and_lighting_drift_are_not_changes(self):
        out = self.w.check(with_parts([PLACED]), 1)
        self.assertTrue(out.nothing_changed)
        self.assertIsNone(out.decision)
        out = self.w.check(with_parts([PLACED], light=25), 1)
        self.assertTrue(out.nothing_changed)
        self.assertIsNone(out.change.box)

    def test_a_new_part_is_boxed_and_cropped(self):
        out = self.w.check(with_parts([PLACED, (400, 300, 60, 30, RED)]), 1)
        self.assertFalse(out.nothing_changed)
        x0, y0, x1, y1 = out.change.box
        self.assertTrue(390 <= x0 <= 405 and 295 <= y0 <= 305 and 455 <= x1 <= 470 and 325 <= y1 <= 340, out.change.box)
        self.assertEqual(out.change.box, out.change.recent_box)
        crop = out.change.crop
        self.assertEqual(crop.shape[0], self.w.panel_px)
        self.assertGreater(crop.shape[1], 2 * crop.shape[0])         # three panels side by side
        self.assertLess(out.change.timings_ms["total"], 200)

    def test_a_moved_part_shows_both_places_since_the_step_started(self):
        self.w.check(with_parts([PLACED, (400, 300, 60, 30, RED)]), 1)          # put down
        out = self.w.check(with_parts([PLACED, (440, 300, 60, 30, RED)]), 1)    # nudged right
        self.assertFalse(out.nothing_changed)
        x0, _, x1, _ = out.change.box               # the part where it is now (it was not there at the start)
        self.assertTrue(435 <= x0 <= 445 and 495 <= x1 <= 510, out.change.box)
        rx0, _, rx1, _ = out.change.recent_box      # since the last look: the strips it left and covered
        self.assertTrue(rx0 <= 405 and rx1 >= 495, out.change.recent_box)

    def test_a_moved_old_part_is_seen(self):
        out = self.w.check(with_parts([(160, 100, 80, 40, BLUE)]), 1)
        self.assertEqual(len(out.change.regions), 2)      # where it was and where it is

    def test_the_whole_view_changing_gives_no_box(self):
        out = self.w.check(np.full((480, 640, 3), (20, 200, 20), np.uint8), 1)
        self.assertFalse(out.nothing_changed)
        self.assertIsNone(out.change.box)
        self.assertIsNone(out.change.crop)
        self.assertEqual(out.reason, "whole view changed")

    def test_step_done_moves_the_start(self):
        self.w.check(with_parts([PLACED, (400, 300, 60, 30, RED)]), 1)
        self.w.step_done(1)
        out = self.w.check(with_parts([PLACED, (400, 300, 60, 30, RED)]), 2)
        self.assertTrue(out.nothing_changed)
        self.assertIsNone(out.change.box)


class RecordingJudge:
    name = "vision-test"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def judge(self, frame, plan, step, crop=False):
        self.calls.append((frame, step, crop))
        return self.replies.pop(0) if self.replies else {"state": "in_progress", "confidence": 0.9, "seen": ""}


def mistake(problem, fix, confidence=0.9):
    return {"state": "mistake", "confidence": confidence, "seen": "a red block", "problem": problem, "fix": fix}


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class PipelineTests(unittest.TestCase):
    """A misplaced part is caught while the user is still on the step, with a box and a spoken fix."""

    def setUp(self):
        from jarvis_loop.plan import PlanPipeline, load_plan
        from jarvis_loop.scene import SceneWatcher
        from jarvis_vision.preprocess import FrameGate
        self.plan = load_plan(str(PLANS / "paper_airplane.json"))
        self.judge = RecordingJudge([{"state": "in_progress", "confidence": 0.9, "seen": "a blue block"},
                                     mistake("The red block is to the right of the blue one's corner.",
                                             "Slide it about two centimetres left.")])
        self.p = PlanPipeline(self.plan, self.judge, gate=FrameGate(still_frames=2), fast=SceneWatcher(),
                              min_interval=0.0)
        self.t = 0.0

    def hold(self, frame, n=3):
        out = []
        for _ in range(n):
            self.t += 0.25
            r = self.p.process(frame, self.t)
            if r is not None:
                out.append(r)
        return out

    def test_settled_view_is_looked_at_once_and_only_when_it_changed(self):
        empty = with_parts([PLACED])
        first = self.hold(empty)                          # first look: the whole frame, no crop yet
        self.assertEqual([r.status for r in first], [Status.IN_PROGRESS])
        self.assertEqual(len(self.judge.calls), 1)
        self.assertIs(self.judge.calls[0][2], False)
        self.hold(with_parts([PLACED], light=40), 1)      # the light flickers (motion for the gate) ...
        self.hold(empty)                                  # ... and back: nothing changed, no model call
        self.assertEqual(len(self.judge.calls), 1)

        hand = empty.copy()
        cv2.circle(hand, (420, 320), 90, (60, 70, 80), -1)
        self.hold(hand, 1)
        results = self.hold(with_parts([PLACED, (440, 300, 60, 30, RED)]), 3)
        self.assertEqual(len(self.judge.calls), 2)
        frame, step, crop = self.judge.calls[1]
        self.assertEqual((step, crop), (1, "scene"))
        self.assertEqual(frame.shape[0], 448)                    # the three-panel picture, not the frame
        self.assertEqual(len(results), 1)
        r = results[0]
        self.assertEqual(r.status, Status.INCORRECT)
        self.assertEqual(r.step, 1)                              # still on the step
        self.assertEqual(r.correction["say"],
                         "The red block is to the right of the blue one's corner. Slide it about two centimetres left.")
        x0, y0, x1, y1 = r.correction["box"]
        self.assertTrue(430 <= x0 <= 445 and 495 <= x1 <= 510, r.correction["box"])

    def test_a_settle_inside_the_interval_keeps_its_crop_and_box(self):
        self.p.min_interval = 1.0
        self.hold(with_parts([PLACED]), 3)                 # settles and is looked at at t=0.75
        red = with_parts([PLACED, (440, 300, 60, 30, RED)])
        results = self.hold(red, 3)                        # put down at 1.0, settled at 1.5: too soon
        self.assertEqual((len(self.judge.calls), results), (1, []))
        results = self.hold(red, 1)                        # 1.75: a plain frame, but the settle's crop is kept
        self.assertEqual(len(self.judge.calls), 2)
        self.assertEqual(self.judge.calls[1][2], "scene")
        self.assertIsNotNone(results[0].correction["box"])

    def test_a_judge_without_crop_gets_whole_frames(self):
        class Plain:
            name = "plain"
            calls = []

            def judge(self, frame, plan, step):
                Plain.calls.append(frame.shape)
                return {"state": "in_progress", "confidence": 0.9, "seen": ""}

        self.p.judge = Plain()
        self.hold(with_parts([PLACED]))
        self.hold(with_parts([PLACED, (440, 300, 60, 30, RED)]))
        self.assertEqual(Plain.calls, [(480, 640, 3), (480, 640, 3)])


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class PromptTests(unittest.TestCase):
    def test_scene_crop_prompt(self):
        from jarvis_loop.plan import judge_prompt, load_plan
        plan = load_plan(str(PLANS / "paper_airplane.json"))
        text = judge_prompt(plan, 1, crop="scene")
        self.assertIn("three panels", text)
        self.assertNotIn("breadboard", text)
        self.assertIn("breadboard", judge_prompt(plan, 1, crop=True))
        self.assertNotIn("three panels", judge_prompt(plan, 1))


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        try:
            from flask import Flask
        except ImportError:
            self.skipTest("flask not installed")
        from jarvis_loop import api
        self.api = api
        self.judge = RecordingJudge([{"state": "in_progress", "confidence": 0.9, "seen": "an empty table"},
                                     mistake("The red block is too far right.", "Move it left.")])
        self.now = [100.0]
        patches = [mock.patch.object(api, "judge_factory", lambda: self.judge),
                   mock.patch.object(api, "advisor_factory", side_effect=RuntimeError("no key")),
                   mock.patch.object(api, "clock", lambda: self.now[0]),
                   mock.patch.object(api, "background_judging", False),
                   mock.patch.dict(api._sessions, {}, clear=True)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        app = Flask(__name__)
        app.register_blueprint(api.loop_bp)
        self.client = app.test_client()
        self.plan = (PLANS / "paper_airplane.json").read_text(encoding="utf-8")

    def post(self, sid, img):
        self.now[0] += 0.25                         # four frames a second, like the page
        ok, buf = cv2.imencode(".png", img)
        return self.client.post(f"/api/loop/sessions/{sid}/frame", content_type="multipart/form-data",
                                data={"frame": (io.BytesIO(buf.tobytes()), "f.png")}).get_json()

    def test_session_watches_by_default_and_sends_the_box(self):
        import json
        r = self.client.post("/api/loop/sessions", json={"plan": json.loads(self.plan)})
        self.assertEqual(r.status_code, 201, r.get_json())
        body = r.get_json()
        sid = body["id"]
        self.assertTrue(body["state"]["watch"])
        self.assertFalse(body["state"]["fast"])
        events = []
        for img in [with_parts([PLACED])] * 4 + [with_parts([PLACED, (440, 300, 60, 30, RED)])] * 5:
            answer = self.post(sid, img)
            events += answer["events"]
        advice = [e for e in events if e["kind"] == "advice"]
        self.assertEqual(len(advice), 1, events)
        self.assertEqual(advice[0]["text"], "The red block is too far right. Move it left.")
        self.assertEqual(advice[0]["correction"]["box"], answer["state"]["correction"]["box"])
        self.assertEqual(answer["state"]["step"], 1)



@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class DemoTests(unittest.TestCase):
    def test_demo_catches_the_gap_during_step_2(self):
        from contextlib import redirect_stdout

        from jarvis_loop.scenedemo import main
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main([]), 0)
        text = out.getvalue()
        fix = next(line for line in text.splitlines() if "Slide the red block left" in line)
        self.assertIn("box [", fix)
        self.assertLess(text.index("(on step 2)"), text.index("Slide the red block left"))
        self.assertIn("Build complete", text)


if __name__ == "__main__":
    unittest.main()
