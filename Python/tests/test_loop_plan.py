"""The loop following a plain-language plan from jarvis_instructions (TaskInstructions)."""
import base64
import io
import json
import queue
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from jarvis_instructions import ScriptedBackend, TaskInstructions, generate_instructions
from jarvis_loop import LoopEngine
from jarvis_loop.demo import main as demo_main, plan_script, run
from jarvis_loop.model import GeminiAdvisor
from jarvis_loop.plan import (
    GeminiStepJudge, PlanPipeline, PlanStep, ScriptedJudge, StepJudgement, build_from_plan, judge_prompt,
    load_plan, parse_judgement, plan_intro,
)
from jarvis_vision.gemini import GeminiError, GeminiRecognizer
from jarvis_vision.models import Status

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

ROOT = Path(__file__).resolve().parent.parent
PLANS = ROOT / "examples" / "instructions"
EXAMPLES = ("paper_airplane", "led_breadboard", "bike_tube")


def plan(name="paper_airplane"):
    return load_plan(str(PLANS / f"{name}.json"))


def verdict(state, confidence=0.9, **kw):
    return {"state": state, "confidence": confidence, "seen": kw.pop("seen", "something"), **kw}


MISTAKE = verdict("mistake", problem="The fold is across the width", fix="Unfold it and fold lengthwise.")


class Harness:
    def __init__(self, name="paper_airplane", judge=None, **kw):
        self.plan = plan(name)
        self.events = []
        self.pipeline = PlanPipeline(self.plan, judge or ScriptedJudge(), min_interval=0.0)
        self.engine = LoopEngine(self.pipeline, outputs=[self.events.append], intro=plan_intro(self.plan),
                                 finished_text="Task complete. Nice work!", **kw)
        self.t = 0.0
        self.engine.start(0.0)

    def show(self, frame):
        self.t += 1.0
        return self.engine.on_frame(frame, self.t)

    @staticmethod
    def kinds(events):
        return [e.kind for e in events]


class PlanTests(unittest.TestCase):
    def test_every_example_plan_becomes_steps_the_loop_can_follow(self):
        for name in EXAMPLES:
            with self.subTest(plan=name):
                p = plan(name)
                build = build_from_plan(p)
                self.assertEqual([s.index for s in build.steps], list(range(1, len(p.steps) + 1)))
                self.assertIsInstance(build.steps[0], PlanStep)
                self.assertEqual(build.steps[0].expected_result, p.steps[0].expected_result)
                self.assertEqual(build.name, p.title)
                self.assertRegex(build.build_id, r"^[a-z0-9_]+$")
                LoopEngine(PlanPipeline(p, ScriptedJudge()))  # accepted by the engine

    def test_a_request_for_clarification_is_not_a_plan(self):
        vague = TaskInstructions.from_dict({"needs_clarification": True, "clarifying_questions": ["Fix what?"]})
        with self.assertRaises(ValueError) as ctx:
            PlanPipeline(vague, ScriptedJudge())
        self.assertIn("Fix what?", str(ctx.exception))

    def test_intro_has_the_goal_materials_safety_and_assumptions(self):
        lines = plan_intro(plan("led_breadboard"))
        self.assertIn("Light an LED", lines[0])
        self.assertTrue(any(l.startswith("You will need: breadboard (1), red LED (1)") for l in lines))
        self.assertTrue(any(l.startswith("Safety: Never connect an LED") for l in lines))
        self.assertTrue(any(l.startswith("I am assuming:") for l in lines))

    def test_judge_prompt_says_what_the_camera_should_see(self):
        p = plan()
        prompt = judge_prompt(p, 2)
        self.assertIn("Current step 2 of 5: " + p.steps[1].instruction, prompt)
        self.assertIn("the camera should see: " + p.steps[1].expected_result, prompt)
        self.assertIn(p.steps[1].common_mistakes[0], prompt)
        self.assertIn("1. " + p.steps[0].instruction, prompt)          # what is already done
        self.assertIn("The step after this one: " + p.steps[2].instruction, prompt)
        self.assertIn("No steps are finished yet.", judge_prompt(p, 1))

    def test_parse_judgement(self):
        got = parse_judgement('```json\n{"state": "Mistake", "confidence": "0.8", "seen": "a sheet", '
                              '"problem": " folded wrong ", "fix": null}\n```')
        self.assertEqual(got, {"state": "mistake", "confidence": 0.8, "seen": "a sheet",
                               "problem": "folded wrong", "fix": None, "step_action":"stay"})
        self.assertEqual(parse_judgement('{"state": "finished", "confidence": 7}')["state"], "unclear")
        self.assertEqual(parse_judgement('{"state": "done", "confidence": 7}')["confidence"], 1.0)
        self.assertEqual(parse_judgement('{"state": "done", "confidence": "high"}')["confidence"], 0.0)
        for bad in ("not json", "[1, 2]", ""):
            with self.assertRaises(ValueError):
                parse_judgement(bad)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = PlanPipeline(plan(), ScriptedJudge(), min_interval=0.0)

    def test_done_moves_to_the_next_step_and_finishes_at_the_end(self):
        for step in range(1, 6):
            result = self.pipeline.process(verdict("done"), float(step))
            self.assertEqual((result.status, result.step), (Status.CORRECT, step))
        self.assertTrue(self.pipeline.finished)
        self.assertIsNone(self.pipeline.process(verdict("done"), 9.0))

    def test_mistake_carries_the_problem_and_the_fix(self):
        result = self.pipeline.process(MISTAKE, 1.0)
        self.assertIsInstance(result, StepJudgement)
        self.assertEqual(result.status, Status.INCORRECT)
        self.assertEqual((result.problem, result.fix), ("The fold is across the width", "Unfold it and fold lengthwise."))
        self.assertEqual(result.to_dict()["problem"], "The fold is across the width")
        self.assertEqual(self.pipeline.step, 1)

    def test_progress_is_reported_once_and_a_changed_mistake_again(self):
        self.assertEqual(self.pipeline.process(verdict("in_progress"), 1.0).status, Status.IN_PROGRESS)
        self.assertIsNone(self.pipeline.process(verdict("in_progress"), 2.0))
        self.assertIsNotNone(self.pipeline.process(MISTAKE, 3.0))
        self.assertIsNone(self.pipeline.process(MISTAKE, 4.0))                       # same mistake, no gate
        self.assertIsNotNone(self.pipeline.process({**MISTAKE, "problem": "Torn"}, 5.0))

    def test_unclear_and_unsure_judgements_change_nothing(self):
        self.assertIsNone(self.pipeline.process(verdict("unclear"), 1.0))
        self.assertIsNone(self.pipeline.process(verdict("done", confidence=0.4), 2.0))
        self.assertIsNone(self.pipeline.process(verdict("mistake", confidence=0.3, problem="?"), 3.0))
        self.assertEqual(self.pipeline.step, 1)
        self.assertEqual(self.pipeline.last_judgement.reason, "low_confidence_judgement")

    def test_confirm_moves_on_without_the_model(self):
        result = self.pipeline.confirm(1.0)
        self.assertEqual((result.status, result.method), (Status.CORRECT, "confirmed by the user"))
        self.assertEqual(self.pipeline.step, 2)

    def test_checks_are_at_least_min_interval_apart(self):
        calls = []

        class Counting:
            def judge(self, frame, plan, step):
                calls.append(frame)
                return verdict("in_progress")

        pipeline = PlanPipeline(plan(), Counting(), min_interval=4.0)
        for t in (0.0, 1.0, 3.9, 4.0, 5.0, 8.0):
            pipeline.process(t, t)
        self.assertEqual(calls, [0.0, 4.0, 8.0])

    def test_with_a_gate_it_looks_once_per_settle_and_waits_out_the_interval(self):
        class Gate:
            motion_threshold = 0.002

            def __init__(self):
                self.last_motion = 0.0

            def update(self, frame):
                self.last_motion = 1.0 if frame == "moving" else 0.0
                return frame == "settled"

        calls = []

        class Counting:
            def judge(self, frame, plan, step):
                calls.append(frame)
                return verdict("in_progress")

        pipeline = PlanPipeline(plan(), Counting(), gate=Gate(), min_interval=4.0)
        script = [(0.0, "still"), (1.0, "settled"), (2.0, "still"),          # looked at t=1
                  (3.0, "moving"), (3.5, "settled"), (4.0, "still"),         # settled too soon: remembered
                  (5.0, "still"),                                            # ...and looked at once 4 s have passed
                  (6.0, "settled"), (7.0, "moving"), (9.5, "still")]         # moved again before the interval: dropped
        looked = []
        for t, frame in script:
            before = len(calls)
            pipeline.process(frame, t)
            if len(calls) > before:
                looked.append(t)
        self.assertEqual(looked, [1.0, 5.0])


class EngineTests(unittest.TestCase):
    def test_start_says_the_intro_then_step_one(self):
        h = Harness("led_breadboard")
        self.assertEqual(h.kinds(h.events)[-1], "step")
        self.assertTrue(all(k == "note" for k in h.kinds(h.events)[:-1]))
        self.assertTrue(any("Safety:" in e.text for e in h.events))
        self.assertIn("Step 1 of 5: Push the 220 ohm resistor", h.events[-1].text)

    def test_mistake_then_fix_then_done(self):
        h = Harness()
        self.assertEqual(h.kinds(h.show(verdict("in_progress"))), ["status"])        # plain progress: silence
        mistake = h.show(MISTAKE)
        self.assertEqual(h.kinds(mistake), ["status", "advice"])
        self.assertEqual(mistake[1].text, "The fold is across the width. Unfold it and fold lengthwise.")
        fixed = h.show(verdict("in_progress"))
        self.assertEqual(h.kinds(fixed), ["status", "advice"])
        self.assertIn("That is fixed", fixed[1].text)
        done = h.show(verdict("done"))
        self.assertEqual(h.kinds(done), ["status", "step"])
        self.assertIn("Step 2 of 5", done[1].text)

    def test_speech_after_a_mistake_is_answered_with_it(self):
        h = Harness()
        h.show(MISTAKE)
        reply = h.engine.on_speech("is this right?", 5.0)[1]
        self.assertIn("The fold is across the width", reply.text)

    def test_whole_task_ends_with_task_complete(self):
        h = Harness()
        for _ in h.plan.steps:
            events = h.show(verdict("done"))
        self.assertEqual(events[-1].kind, "finished")
        self.assertEqual(events[-1].text, "Task complete. Nice work!")

    def test_confirm_step_moves_on_and_is_ignored_for_measured_builds(self):
        h = Harness()
        self.assertIn("Step 2 of 5", h.engine.confirm_step(1.0)[1].text)
        from jarvis_loop.demo import SceneDetector
        from jarvis_vision.models import BuildSpec
        from jarvis_vision.pipeline import MonitorPipeline
        build = BuildSpec.from_dict(json.loads((ROOT / "examples/builds/tiny_tower.json").read_text()))
        engine = LoopEngine(MonitorPipeline(SceneDetector(), build))
        engine.start(0.0)
        self.assertEqual(engine.confirm_step(1.0), [])

    def test_a_failing_vision_model_is_a_warning_and_the_task_goes_on(self):
        class Flaky:
            def __init__(self):
                self.fail = True

            def judge(self, frame, plan, step):
                if self.fail:
                    raise GeminiError("Gemini returned HTTP 503", 503)
                return frame

        judge = Flaky()
        h = Harness(judge=judge)
        self.assertEqual(h.kinds(h.show(verdict("done"))), ["warning"])
        judge.fail = False
        self.assertEqual(h.kinds(h.show(verdict("done"))), ["status", "step"])

    def test_main_model_is_told_what_the_camera_should_see_and_what_went_wrong(self):
        class Client:
            model = "gemini-test"
            prompts = []

            def complete(self, prompt, temperature=0.8):
                self.prompts.append(prompt)
                return json.dumps({"feedback": "Unfold it and fold the long way."})

        h = Harness(advisor=GeminiAdvisor(client=Client()))
        advice = h.show({**MISTAKE, "fix": None})[1]     # no fix from the judge: the advisor words one
        self.assertEqual((advice.text, advice.source), ("Unfold it and fold the long way.", "gemini-test"))
        prompt = Client.prompts[-1]
        self.assertIn("Task: Fold a classic paper airplane", prompt)
        self.assertIn("the camera should see: " + h.plan.steps[0].expected_result, prompt)
        self.assertIn("- Mistake: The fold is across the width", prompt)
        self.assertNotIn("No mistakes detected", prompt)

    def test_a_mistake_with_its_fix_is_spoken_without_the_advisor(self):
        class Client:
            model = "gemini-test"
            calls = 0

            def complete(self, prompt, temperature=0.8):
                Client.calls += 1
                return json.dumps({"feedback": "never used"})

        h = Harness(advisor=GeminiAdvisor(client=Client()))
        advice = h.show(MISTAKE)[1]
        self.assertEqual(advice.text, "The fold is across the width. Unfold it and fold lengthwise.")
        self.assertEqual((advice.trigger, Client.calls), ("vision", 0))


class GeminiJudgeTests(unittest.TestCase):
    REPLY = json.dumps({"state": "done", "confidence": 0.92, "seen": "A sheet with one crease.",
                        "problem": None, "fix": None})

    def recognizer(self, sent):
        def transport(url, headers, body):
            sent.update(url=url, body=body)
            return {"candidates": [{"content": {"parts": [{"text": self.REPLY}]}}]}

        return GeminiRecognizer(api_key="k", model="gemini-3.8-flash", transport=transport)

    def test_sends_the_photo_and_the_step_to_gemini(self):
        sent = {}
        judge = GeminiStepJudge(self.recognizer(sent))
        got = judge.judge(b"\xff\xd8JPEGDATA", plan(), 1)
        self.assertEqual((got["state"], got["confidence"]), ("done", 0.92))
        self.assertEqual(judge.name, "gemini-3.8-flash")
        text, image = sent["body"]["contents"][0]["parts"]
        self.assertIn("A single straight crease runs down the middle", text["text"])
        self.assertEqual(image["inline_data"]["mime_type"], "image/jpeg")
        self.assertEqual(base64.b64decode(image["inline_data"]["data"]), b"\xff\xd8JPEGDATA")

    def test_uses_ask_about_image_when_the_client_has_it(self):
        client = mock.Mock(spec=["ask_about_image", "model"])
        client.model = "m"
        client.ask_about_image.return_value = self.REPLY
        self.assertEqual(GeminiStepJudge(client).judge(b"\x89PNG....", plan(), 1)["state"], "done")
        image, mime, prompt = client.ask_about_image.call_args[0]
        self.assertEqual(mime, "image/png")
        self.assertIn("Current step 1 of 5", prompt)

    @unittest.skipIf(cv2 is None, "numpy/opencv not installed")
    def test_camera_frames_preserve_detail_with_a_bounded_jpeg_size(self):
        sent = {}
        frame = np.full((1500, 2000, 3), 128, np.uint8)
        GeminiStepJudge(self.recognizer(sent)).judge(frame, plan(), 1)
        data = base64.b64decode(sent["body"]["contents"][0]["parts"][1]["inline_data"]["data"])
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape[:2], (1440, 1920))

    def test_an_unusable_reply_reaches_the_user_as_a_warning(self):
        client = mock.Mock(spec=["ask_about_image", "model"])
        client.model = "m"
        client.ask_about_image.return_value = "I think it looks fine!"
        h = Harness(judge=GeminiStepJudge(client))
        events = h.show(b"\xff\xd8x")
        self.assertEqual(h.kinds(events), ["warning"])
        self.assertIn("valid JSON", events[0].detail)

    def test_no_api_key_is_a_clear_error(self):
        import os
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                GeminiStepJudge()
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))


class InstructionGeneratorTests(unittest.TestCase):
    """The plan as jarvis_instructions really produces it, straight into the loop."""

    def test_generated_plan_is_followed_to_the_end(self):
        backend = ScriptedBackend([(PLANS / "bike_tube.json").read_text()], name="qwen-test")
        generated = generate_instructions("help me replace a bike inner tube", backend)
        self.assertEqual(generated.meta["model"], "qwen-test")
        events = []
        pipeline = PlanPipeline(generated, ScriptedJudge(), min_interval=0.0)
        engine = LoopEngine(pipeline, outputs=[events.append], intro=plan_intro(generated), idle_after=10)
        run(pipeline.build, plan_script(generated, idle_wait=11), engine)
        self.assertTrue(engine.finished)
        self.assertEqual([e.step for e in events if e.kind == "step"], [s.index for s in generated.steps])
        self.assertEqual({e.trigger for e in events if e.kind == "advice"}, {"vision", "speech", "idle"})

    def test_the_json_round_trip_the_api_uses(self):
        for name in EXAMPLES:
            wire = json.loads(json.dumps(plan(name).to_dict()))      # what /api/instructions/generate returns
            self.assertEqual(len(build_from_plan(TaskInstructions.from_dict(wire)).steps), len(plan(name).steps))

    def test_a_vague_request_stops_with_the_questions(self):
        from jarvis_loop.live import plan_from_task
        reply = json.dumps({"needs_clarification": True, "clarifying_questions": ["What do you want to fix?"]})
        with mock.patch("jarvis_instructions.backends.OpenAICompatBackend", return_value=ScriptedBackend([reply])), \
                mock.patch("jarvis_instructions.backends.make_backend", return_value=ScriptedBackend([reply]),
                           create=True):
            with self.assertRaises(ValueError) as ctx:
                plan_from_task("fix it")
        self.assertIn("What do you want to fix?", str(ctx.exception))

    def test_saved_examples_endpoint_feeds_the_loop(self):
        try:
            from flask import Flask
            from jarvis_instructions import api
        except ImportError:
            self.skipTest("flask not installed")
        if not hasattr(api, "examples"):
            self.skipTest("this version of jarvis_instructions has no /examples endpoint")
        app = Flask(__name__)
        app.register_blueprint(api.instructions_bp)
        client = app.test_client()
        listed = client.get("/api/instructions/examples").get_json()
        self.assertTrue(listed)
        for item in listed:
            body = client.get(f"/api/instructions/examples/{item['id']}").get_json()
            pipeline = PlanPipeline(TaskInstructions.from_dict(body), ScriptedJudge(), min_interval=0.0)
            self.assertEqual(pipeline.build.name, item["title"])


class DemoTests(unittest.TestCase):
    def test_demo_runs_every_example_plan(self):
        for name in EXAMPLES:
            with self.subTest(plan=name), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(demo_main(["--plan", str(PLANS / f"{name}.json")]), 0)
                self.assertIn("Task complete", out.getvalue())

    def test_demo_rejects_a_file_that_is_not_a_plan(self):
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(demo_main(["--plan", str(ROOT / "examples/builds/tiny_tower.json")]), 2)
        self.assertIn("Could not read", err.getvalue())


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class LiveTests(unittest.TestCase):
    """live.main in plan mode on a fake camera and a fake vision model."""

    class Capture:
        def __init__(self, frames):
            self.frames, self.released = list(frames), False

        def isOpened(self):
            return True

        def get(self, prop):
            return 0

        def read(self):
            return (True, self.frames.pop(0)) if self.frames else (False, None)

        def release(self):
            self.released = True

    @staticmethod
    def table(shade, n=8):
        """A textured table; a different shade is a visibly different scene. Held still for n frames."""
        rng = np.random.default_rng(1)
        base = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        return [np.clip(base.astype(int) + shade, 0, 255).astype(np.uint8)] * n

    def run_main(self, *args, verdicts=(), typed=(), frames=None):
        from jarvis_loop.camera import FrameSource
        from jarvis_loop.live import main as live_main

        replies = list(verdicts)

        class Judge:
            name = "vision-test"
            calls = 0

            def judge(self, frame, plan, step):
                Judge.calls += 1
                return replies.pop(0) if replies else verdict("in_progress")

        self.judge = Judge
        self.cap = self.Capture(frames if frames is not None else
                                self.table(0) + self.table(60) + self.table(-60) + self.table(30))
        commands = queue.Queue()
        for line in typed:
            commands.put(line)
        with mock.patch("jarvis_loop.live._stdin_lines", return_value=commands), \
                mock.patch("jarvis_loop.live.make_judge", return_value=Judge()), \
                mock.patch("jarvis_loop.camera.FrameSource",
                           side_effect=lambda source: FrameSource(source, open_capture=lambda s: self.cap,
                                                                  clock=iter(range(0, 10000, 5)).__next__)), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            code = live_main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_follows_a_plan_file_from_the_camera(self):
        code, out, _ = self.run_main("--plan", str(PLANS / "paper_airplane.json"), "--still-frames", "3", "--no-watch",
                                     verdicts=[verdict("done"), MISTAKE, verdict("done")])
        self.assertEqual(code, 0)
        self.assertIn("steps judged by vision-test", out)
        self.assertIn("Task: Fold a classic paper airplane", out)
        self.assertIn("Step 2 of 5", out)
        self.assertIn("The fold is across the width. Unfold it and fold lengthwise.", out)
        self.assertIn("Step 3 of 5", out)
        self.assertEqual(self.judge.calls, 4)      # one look per settle, not one per frame (32 frames)
        self.assertTrue(self.cap.released)

    def test_typing_n_confirms_the_step(self):
        code, out, _ = self.run_main("--plan", str(PLANS / "paper_airplane.json"), typed=["n", "n"],
                                     frames=self.table(0, 2))
        self.assertEqual(code, 0)
        self.assertIn("Step 3 of 5", out)
        self.assertNotIn("YOU:", out)

    def test_task_text_is_planned_first(self):
        with mock.patch("jarvis_loop.live.plan_from_task", return_value=plan("led_breadboard")) as planner:
            code, out, _ = self.run_main("--task", "light an LED", frames=self.table(0, 2))
        self.assertEqual(code, 0)
        planner.assert_called_once_with("light an LED")
        self.assertIn("Safety: Never connect an LED", out)

    def test_start_up_errors(self):
        from jarvis_loop.live import main as live_main
        with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            self.assertEqual(live_main([]), 2)
            self.assertEqual(live_main(["a.json", "--plan", "b.json"]), 2)
            self.assertEqual(live_main(["--plan", "no/such/plan.json"]), 2)
            with mock.patch("jarvis_loop.live.make_judge", side_effect=RuntimeError("GEMINI_API_KEY is not set")):
                self.assertEqual(live_main(["--plan", str(PLANS / "paper_airplane.json")]), 2)
            with mock.patch("jarvis_loop.live.plan_from_task",
                            side_effect=RuntimeError("could not reach the LLM server")):
                self.assertEqual(live_main(["--task", "fold a plane"]), 2)
        text = err.getvalue()
        self.assertIn("exactly one of", text)
        self.assertIn("GEMINI_API_KEY", text)
        self.assertIn("could not reach the LLM server", text)


if __name__ == "__main__":
    unittest.main()
