"""Fast hole-level corrections: fastcheck templates and verdicts, and synthetic frames through the
PlanPipeline and LoopEngine (and the HTTP API). Frames are cv2 drawings, not photos; the processing
times measured here are of synthetic frames on this machine, not of a camera."""
import io
import json
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import cv2
    import numpy as np

    from jarvis_circuit import load_circuit, to_task_instructions
    from jarvis_loop import LoopEngine
    from jarvis_loop.fastcheck import FastChecker, Item, flip_text, move_text, shift_text
    from jarvis_loop.plan import PlanPipeline
    from jarvis_loop.synth import SynthBoard
    from jarvis_vision.preprocess import FrameGate
except ImportError:
    cv2 = None

CIRCUIT = Path(__file__).resolve().parent.parent / "examples" / "circuits" / "blink_led.json"
R1 = {"kind": "resistor", "holes": ["c1", "c5"]}
LED = {"kind": "led", "holes": ["d5", "d6"]}
W1 = {"kind": "wire", "holes": ["a6", "t-6"]}


def blink_plan():
    return to_task_instructions(load_circuit(CIRCUIT))


def words(text):
    return len(text.split())


class Judge:
    """Stands in for the vision model; records when it is asked."""
    name = "vision-test"

    def __init__(self, reply=None):
        self.calls = 0
        self.reply = reply or {"state": "in_progress", "confidence": 0.9, "seen": "a breadboard"}

    def judge(self, frame, plan, step, crop=False):
        self.calls += 1
        return dict(self.reply)


@unittest.skipIf(cv2 is None, "numpy, opencv or flask not installed")
class TemplateTests(unittest.TestCase):
    led = Item("part", "LED1", {"anode": "e12", "cathode": "e13"}, "led")
    res = Item("part", "R1", {"1": "c1", "2": "c5"}, "resistor")
    wire = Item("wire", "W1", {"from": "a6", "to": "t-6"}, "wire")

    def test_short_fixes(self):
        cases = [
            (move_text(None, self.led, "anode", "e11", "e12"), "Move the LED's long leg one hole right, to e12."),
            (move_text(None, self.res, "2", "c8", "c5"), "Move the resistor leg 3 holes left, to c5."),
            (move_text(None, self.led, "cathode", "f13", "e13"), "Move the LED's short leg across the gap, to e13."),
            (move_text(None, self.wire, "to", "a6", "t-6"), "Wrong row: move the wire end to t-6."),
            (move_text(None, self.led, "anode", "g10", "e12"), "Move the LED's long leg over the gap, to e12."),
            (shift_text(None, self.led, {"anode": "e13", "cathode": "e14"}, self.led.ends),
             "Move the LED one hole left, to e12 and e13."),
            (flip_text(None, self.led, self.led.ends), "Flip the LED: long leg goes in e12."),
        ]
        for got, want in cases:
            self.assertEqual(got, want)
            self.assertLessEqual(words(got), 10, got)
        self.assertIsNone(shift_text(None, self.led, {"anode": "e13", "cathode": "e15"}, self.led.ends))

    def test_left_and_right_follow_the_camera(self):
        scene = SynthBoard(seed=0)
        grid = scene.grid()
        self.assertIn("right, to e12", move_text(None, self.led, "anode", "e11", "e12", grid))
        mirrored = type(grid).from_corners([grid.corners[i] for i in (1, 0, 3, 2)], image_size=grid.image_size)
        self.assertIn("left, to e12", move_text(None, self.led, "anode", "e11", "e12", mirrored))


@unittest.skipIf(cv2 is None, "numpy, opencv or flask not installed")
class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.checker = FastChecker.for_plan(blink_plan(), SynthBoard(seed=0).grid())

    def test_needs_a_circuit_plan(self):
        from jarvis_loop.plan import load_plan

        plain = load_plan(str(Path(__file__).resolve().parent.parent / "examples" / "instructions" / "paper_airplane.json"))
        self.assertIsNone(FastChecker.for_plan(plain, SynthBoard(seed=0).grid()))

    def test_same_strip_is_not_a_mistake(self):
        out = self.checker.verdict(1, {"R1": {"1": "a1", "2": "e5"}})
        self.assertEqual(out.decision, "done")

    def test_part_and_wire_moved_together_is_not_a_mistake(self):
        self.checker.known["R1"] = {"1": "c1", "2": "c5"}
        out = self.checker.verdict(2, {"LED1": {"anode": "d5", "cathode": "d7"}, "W1": {"from": "a7", "to": "t-20"}})
        self.assertEqual(out.decision, "done")

    def test_one_column_off_and_across_the_gap(self):
        out = self.checker.verdict(1, {"R1": {"1": "c1", "2": "c6"}})
        self.assertEqual((out.decision, out.correction["should_be"]), ("mistake", "c5"))
        self.assertEqual(out.correction["say"].split(",")[-1].strip(), "to c5.")
        out = self.checker.verdict(2, {"LED1": {"anode": "d5", "cathode": "g6"}})
        self.assertEqual(out.correction["say"], "Move the LED's short leg across the gap, to d6.")

    def test_reversed_led_when_the_observation_says_which_leg_is_where(self):
        out = self.checker.verdict(2, {"LED1": {"anode": "d6", "cathode": "d5"}, "W1": {"from": "a6", "to": "t-6"}})
        self.assertEqual(out.decision, "mistake")
        self.assertEqual(out.correction["say"], "Flip the LED: long leg goes in d5.")

    def test_unfinished_step_is_in_progress(self):
        out = self.checker.verdict(2, {"LED1": {"anode": "d5", "cathode": "d6"}})
        self.assertEqual(out.decision, "in_progress")


@unittest.skipIf(cv2 is None, "numpy, opencv or flask not installed")
class EndToEndTests(unittest.TestCase):
    """Synthetic frames -> FrameGate -> board check -> engine -> what JARVIS says."""

    def setUp(self):
        self.scene = SynthBoard(seed=11)
        self.plan = blink_plan()
        self.judge = Judge()
        self.events = []
        fast = FastChecker.for_plan(self.plan, self.scene.grid())
        self.pipeline = PlanPipeline(self.plan, self.judge, gate=FrameGate(still_frames=2), fast=fast,
                                     min_interval=0.0)
        self.engine = LoopEngine(self.pipeline, None, outputs=[self.events.append])
        self.engine.start(0.0)
        self.t = 0.0
        self.seed = 0

    def hand(self, parts):
        frame = self.scene.frame(parts, seed=self.seed)
        cv2.ellipse(frame, (320, 240), (140, 90), 20, 0, 360, (120, 160, 220), -1)   # a hand over the board
        return frame

    def settle(self, parts, frames=3):
        """A hand puts the parts down, then the board is still for a few frames (0.25 s apart)."""
        new = []
        for frame in [self.hand(parts)] + [None] * frames:
            self.seed += 1
            self.t += 0.25
            frame = frame if frame is not None else self.scene.frame(parts, seed=self.seed)
            new += self.engine.on_frame(frame, self.t)
        return new

    def spoken(self, events):
        return [(e.kind, e.text) for e in events if e.kind != "status"]

    def test_the_blink_led_build_with_two_mistakes(self):
        self.settle([])                                       # first look: the model is asked once
        self.assertEqual(self.judge.calls, 1)

        out = self.settle([{"kind": "resistor", "holes": ["c1", "c6"]}])
        advice = [e for e in out if e.kind == "advice"][0]
        self.assertEqual(advice.text, "Move the resistor leg one hole left, to c5.")
        self.assertEqual((advice.source, advice.trigger), ("board check", "vision"))
        self.assertEqual(advice.correction["should_be"], "c5")
        self.assertEqual(len(advice.correction["box"]), 4)
        self.assertLess(advice.timings_ms["settle_to_event"], 1500)
        self.assertIn("change", advice.timings_ms)

        out = self.settle([R1])
        self.assertIn("Step 2 of 6", self.spoken(out)[0][1])

        out = self.settle([R1, {"kind": "led", "holes": ["d6", "d7"]}])
        self.assertEqual(self.spoken(out), [("advice", "Move the LED one hole left, to d5 and d6.")])

        out = self.settle([R1, LED])                          # LED fixed, wire not yet: nothing to say
        self.assertEqual(self.spoken(out), [("advice", "That is fixed. " + self.plan.steps[1].instruction)])
        out = self.settle([R1, LED, W1])
        self.assertIn("Step 3 of 6", self.spoken(out)[0][1])
        self.assertEqual(self.judge.calls, 1)                 # the board check answered every settle

        out = self.settle([R1, LED, W1, {"kind": "wire", "holes": ["t-1"], "off": "left"}])
        self.assertIn("Step 4 of 6", self.spoken(out)[0][1])

    def test_processing_time_is_well_under_the_budget(self):
        """Settle-to-event processing on synthetic frames. The 1.5 s budget also has to cover the
        frame interval, the gate's still frames and speech; those are not measured here."""
        self.settle([])
        times = []
        for k in range(5):
            out = self.settle([{"kind": "resistor", "holes": ["c1", f"c{6 + k}"]}])
            advice = [e for e in out if e.kind == "advice"]
            self.assertTrue(advice, k)
            times.append(advice[0].timings_ms["settle_to_event"])
        self.assertLess(max(times), 300, times)

    def test_an_unexplained_change_goes_to_the_model(self):
        self.settle([])
        calls = self.judge.calls
        self.settle([{"kind": "wire", "holes": ["h25", "h29"]}])   # far from anything step 1 places
        self.assertEqual(self.judge.calls, calls + 1)

    def test_nothing_changed_does_not_ask_the_model(self):
        self.settle([])
        calls = self.judge.calls
        self.settle([])
        self.assertEqual(self.judge.calls, calls)

    def test_jsonl_log_has_the_timings(self):
        import tempfile

        from jarvis_loop.outputs import JsonlLog

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "loop.jsonl"
            self.engine.outputs.append(JsonlLog(str(log)))
            self.settle([])
            self.settle([{"kind": "resistor", "holes": ["c1", "c6"]}])
            rows = [json.loads(line) for line in log.read_text().splitlines()]
        advice = [r for r in rows if r["kind"] == "advice"][-1]
        self.assertIn("settle_to_event", advice["timings_ms"])
        self.assertEqual(advice["correction"]["seen_at"], "c6")


@unittest.skipIf(cv2 is None, "numpy, opencv or flask not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        from flask import Flask

        from jarvis_loop import api

        self.api = api
        self.judge = Judge()
        self.now = [100.0]
        for p in (mock.patch.object(api, "judge_factory", lambda: self.judge),
                  mock.patch.object(api, "advisor_factory", lambda: None),
                  mock.patch.object(api, "clock", lambda: self.now[0]),
                  mock.patch.object(api, "background_judging", False),
                  mock.patch.dict(api._sessions, {}, clear=True)):
            p.start()
            self.addCleanup(p.stop)
        app = Flask(__name__)
        app.register_blueprint(api.loop_bp)
        self.client = app.test_client()
        self.scene = SynthBoard(seed=12)

    def post(self, sid, frame):
        self.now[0] += 0.25
        data = cv2.imencode(".png", frame)[1].tobytes()
        return self.client.post(f"/api/loop/sessions/{sid}/frame", content_type="multipart/form-data",
                                data={"frame": (io.BytesIO(data), "frame.png")}).get_json()

    def test_board_in_the_session_gives_corrections(self):
        board = self.scene.grid().to_dict()
        r = self.client.post("/api/loop/sessions", json={"plan": blink_plan().to_dict(), "board": board})
        self.assertEqual(r.status_code, 201, r.get_json())
        sid = r.get_json()["id"]
        self.assertTrue(r.get_json()["state"]["fast"])
        for seed in range(4):      # the empty board, settled: the step's starting picture
            self.post(sid, self.scene.frame([], seed=seed))
        events = []
        for seed, parts in enumerate([[{"kind": "resistor", "holes": ["c1", "c7"]}]] * 5):  # a hand, then three still frames
            frame = self.scene.frame(parts, seed=10 + seed)
            if seed == 0:
                cv2.circle(frame, (300, 200), 120, (120, 160, 220), -1)
            answer = self.post(sid, frame)
            events += answer["events"]
        advice = [e for e in events if e["kind"] == "advice"]
        self.assertEqual(advice[0]["text"], "Move the resistor leg 2 holes left, to c5.")
        self.assertEqual(answer["state"]["correction"]["should_be"], "c5")

    def test_bad_board_is_400_and_no_board_is_the_old_behaviour(self):
        r = self.client.post("/api/loop/sessions", json={"plan": blink_plan().to_dict(), "board": {"corners": [[0, 0]]}})
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/api/loop/sessions", json={"plan": blink_plan().to_dict()})
        self.assertEqual(r.status_code, 201)
        self.assertFalse(r.get_json()["state"]["fast"])


@unittest.skipIf(cv2 is None, "numpy, opencv or flask not installed")
class DemoTests(unittest.TestCase):
    def test_fastdemo_runs(self):
        from contextlib import redirect_stdout

        from jarvis_loop import fastdemo

        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(fastdemo.main([]), 0)
        text = buf.getvalue()
        self.assertIn("Move the resistor leg one hole left, to c5.", text)
        self.assertIn("Move the LED one hole left, to d5 and d6.", text)
        self.assertIn("Step 4 of 6", text)


if __name__ == "__main__":
    unittest.main()
