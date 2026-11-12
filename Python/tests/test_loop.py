import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from jarvis_loop import ConsoleOutput, JsonlLog, LoopEngine, LoopEvent, fallback_advice
from jarvis_loop.advice import AdviceRequest
from jarvis_loop.demo import SceneDetector, main as demo_main, mistaken, run, script
from jarvis_vision.models import BuildSpec, Entity, SceneState, StepSpec
from jarvis_vision.pipeline import MonitorPipeline

BUILDS = Path(__file__).resolve().parent.parent / "examples" / "builds"


def load(name="tiny_tower"):
    return BuildSpec.from_dict(json.loads((BUILDS / f"{name}.json").read_text()))


class FakeAdvisor:
    name = "fake-model"

    def __init__(self, reply="Model advice.", error=None):
        self.reply, self.error, self.requests = reply, error, []

    def advise(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return self.reply


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.25
        return self.now


class Harness:
    """Drives an engine one scene at a time, 0.5 s per frame."""

    def __init__(self, build=None, **kw):
        self.build = build or load()
        self.events = []
        kw.setdefault("outputs", [self.events.append])
        self.engine = LoopEngine(MonitorPipeline(SceneDetector(), self.build), **kw)
        self.t = 0.0

    def scene(self, entities, hand=False):
        return SceneState(timestamp=0.0, entities=list(entities), hand_present=hand, domain=self.build.domain)

    def show(self, entities, n=3, hand=False):
        out = []
        for _ in range(n):
            self.t += 0.5
            out += self.engine.on_frame(self.scene(entities, hand), self.t)
        return out

    def through(self, step):
        return self.build.expected_through(step)

    def wrong(self, step):
        done = self.through(step)
        return done[:-1] + [mistaken(done[-1])]

    def kinds(self, events):
        return [e.kind for e in events]


class EngineTests(unittest.TestCase):
    def test_start_announces_the_first_step(self):
        h = Harness()
        events = h.engine.start(0.0)
        self.assertEqual(h.kinds(events), ["step"])
        self.assertIn("Step 1 of 3", events[0].text)
        self.assertEqual(h.events, events)

    def test_nothing_happens_before_start(self):
        h = Harness()
        self.assertEqual(h.show(h.through(1)), [])
        self.assertEqual(h.engine.on_speech("hello", 1.0), [])
        self.assertEqual(h.engine.tick(100.0), [])

    def test_correct_step_announces_the_next(self):
        h = Harness()
        h.engine.start(0.0)
        events = h.show(h.through(1))
        self.assertEqual(h.kinds(events), ["status", "step"])
        self.assertEqual(events[0].status, "correct")
        self.assertIn("Step 2 of 3", events[1].text)

    def test_mistake_then_fix_both_get_advice(self):
        h = Harness()
        h.engine.start(0.0)
        h.show(h.through(1))
        mistake = h.show(h.wrong(2))
        self.assertEqual(h.kinds(mistake), ["status", "advice"])
        self.assertIn("expected blue, found green", mistake[1].text)
        self.assertEqual((mistake[1].trigger, mistake[1].source), ("vision", "rules"))
        fixed = h.show(h.through(1))
        self.assertEqual(h.kinds(fixed), ["status", "advice"])
        self.assertIn("Next, place", fixed[1].text)

    def test_plain_progress_is_not_narrated(self):
        h = Harness()
        h.engine.start(0.0)
        self.assertEqual(h.kinds(h.show([])), ["status"])

    def test_hand_in_frame_produces_nothing(self):
        h = Harness()
        h.engine.start(0.0)
        self.assertEqual(h.show(h.wrong(1), hand=True), [])

    def test_finishing_the_build(self):
        h = Harness()
        h.engine.start(0.0)
        for step in (1, 2, 3):
            events = h.show(h.through(step))
        self.assertEqual(h.kinds(events), ["status", "finished"])
        self.assertTrue(h.engine.finished)
        self.assertEqual(h.show(h.through(3)), [])
        self.assertEqual(h.engine.tick(1000.0), [])
        reply = h.engine.on_speech("what now?", 1000.0)
        self.assertEqual(reply[1].text, "The build is already complete.")

    def test_speech_is_always_answered(self):
        h = Harness()
        h.engine.start(0.0)
        events = h.engine.on_speech("  what do I do?  ", 1.0)
        self.assertEqual(h.kinds(events), ["user", "advice"])
        self.assertEqual(events[0].text, "what do I do?")
        self.assertEqual(events[1].trigger, "speech")
        self.assertIn("Step 1: Place the red", events[1].text)
        self.assertEqual(h.engine.on_speech("   ", 2.0), [])

    def test_idle_hint_waits_and_does_not_repeat_at_once(self):
        h = Harness(idle_after=10.0)
        h.engine.start(0.0)
        self.assertEqual(h.engine.tick(9.9), [])
        hint = h.engine.tick(10.0)
        self.assertEqual([(e.kind, e.trigger) for e in hint], [("advice", "idle")])
        self.assertEqual(h.engine.tick(15.0), [])
        self.assertEqual(len(h.engine.tick(20.0)), 1)

    def test_activity_resets_the_idle_timer(self):
        h = Harness(idle_after=10.0)
        h.engine.start(0.0)
        h.engine.on_speech("hi", 8.0)
        self.assertEqual(h.engine.tick(12.0), [])
        self.assertEqual(len(h.engine.tick(18.0)), 1)


class RobustnessTests(unittest.TestCase):
    def test_start_twice_announces_once(self):
        h = Harness()
        self.assertEqual(len(h.engine.start(0.0)), 1)
        self.assertEqual(h.engine.start(1.0), [])

    def test_failing_detector_warns_once_and_the_loop_recovers(self):
        h = Harness()
        h.engine.start(0.0)
        good = h.engine.pipeline.detector

        class Broken:
            def detect(self, frame, timestamp):
                raise RuntimeError("network down")

        h.engine.pipeline.detector = Broken()
        events = h.show(h.through(1))
        self.assertEqual(h.kinds(events), ["warning"])
        self.assertEqual(events[0].detail, "RuntimeError: network down")
        h.engine.pipeline.detector = good
        self.assertEqual(h.kinds(h.show(h.through(1))), ["status", "step"])
        h.engine.pipeline.detector = Broken()
        self.assertEqual(h.kinds(h.show(h.through(1), n=1)), ["warning"])  # a new failure is reported again

    def test_scene_from_another_domain_is_a_warning_not_a_crash(self):
        h = Harness()
        h.engine.start(0.0)
        scene = SceneState(timestamp=0.0, entities=[], domain="generic")
        self.assertEqual(h.kinds(h.engine.on_frame(scene, 1.0)), ["warning"])

    def test_builds_the_pipeline_cannot_step_through_are_rejected(self):
        step = load().steps[0]
        for steps in ([], [StepSpec(0, "a", step.adds)], [StepSpec(1, "a", step.adds), StepSpec(3, "b", [])]):
            with self.assertRaises(ValueError):
                LoopEngine(MonitorPipeline(SceneDetector(), BuildSpec("x", "x", steps)))


class AdvisorTests(unittest.TestCase):
    def test_advisor_gets_context_and_its_reply_is_used(self):
        advisor = FakeAdvisor()
        h = Harness(advisor=advisor, clock=FakeClock())
        h.engine.start(0.0)
        h.show(h.through(1))
        h.show(h.wrong(2))
        events = h.engine.on_speech("is this right?", 10.0)
        self.assertEqual((events[1].text, events[1].source), ("Model advice.", "fake-model"))
        self.assertEqual(events[1].timings_ms, {"advice": 250.0})
        request = advisor.requests[-1]
        self.assertEqual((request.trigger, request.narration, request.step.index), ("speech", "is this right?", 2))
        self.assertEqual(request.result.status.value, "incorrect")
        self.assertEqual(request.history[-1], ("user", "is this right?"))
        self.assertIn(("jarvis", "Model advice."), request.history)

    def test_failing_advisor_falls_back(self):
        h = Harness(advisor=FakeAdvisor(error=RuntimeError("timeout")))
        h.engine.start(0.0)
        event = h.engine.on_speech("help", 1.0)[1]
        self.assertEqual((event.source, event.detail), ("fallback", "timeout"))
        self.assertIn("Step 1", event.text)

    def test_empty_reply_falls_back(self):
        h = Harness(advisor=FakeAdvisor(reply="   "))
        h.engine.start(0.0)
        event = h.engine.on_speech("help", 1.0)[1]
        self.assertEqual(event.source, "fallback")

    def test_status_events_carry_vision_timing(self):
        h = Harness(clock=FakeClock())
        h.engine.start(0.0)
        status = h.show(h.through(1))[0]
        self.assertEqual(status.timings_ms, {"vision": 250.0})


class GeminiAdvisorTests(unittest.TestCase):
    class Client:
        model = "gemini-test"

        def __init__(self, reply='{"feedback": "Swap it for the blue brick."}', error=None):
            self.reply, self.error, self.prompts = reply, error, []

        def complete(self, prompt, temperature=0.8):
            self.prompts.append(prompt)
            if self.error:
                raise self.error
            return self.reply

    def harness(self, client):
        from jarvis_loop.model import GeminiAdvisor
        h = Harness(advisor=GeminiAdvisor(client=client))
        h.engine.start(0.0)
        return h

    def test_mistake_is_worded_by_the_model_from_the_verifier_result(self):
        client = self.Client()
        h = self.harness(client)
        h.show(h.through(1))
        advice = h.show(h.wrong(2))[1]
        self.assertEqual((advice.text, advice.source), ("Swap it for the blue brick.", "gemini-test"))
        prompt = client.prompts[-1]
        self.assertIn("Task: " + h.build.name, prompt)
        self.assertIn("Current step: 2 of 3", prompt)
        self.assertIn(h.build.steps[1].instruction, prompt)
        self.assertIn("expected blue, found green", prompt)
        self.assertNotIn("The user just said", prompt)

    def test_speech_is_sent_once_with_the_conversation_so_far(self):
        client = self.Client()
        h = self.harness(client)
        h.engine.on_speech("where does it go?", 1.0)
        h.engine.on_speech("and then?", 2.0)
        prompt = client.prompts[-1]
        self.assertIn("nothing to report", prompt)                   # no vision result yet
        self.assertIn("- User: where does it go?", prompt)
        self.assertIn("- JARVIS: Swap it for the blue brick.", prompt)
        self.assertEqual(prompt.count("and then?"), 1)

    def test_idle_asks_for_a_hint(self):
        client = self.Client()
        h = self.harness(client)
        h.engine.tick(100.0)
        self.assertIn("no progress for a while", client.prompts[-1])

    def test_model_failure_or_unusable_reply_falls_back_to_the_rules(self):
        from jarvis_vision.gemini import GeminiError
        for client in (self.Client(error=GeminiError("Gemini returned HTTP 503", 503)), self.Client(reply="{}")):
            event = self.harness(client).engine.on_speech("help", 1.0)[1]
            self.assertEqual(event.source, "fallback")
            self.assertIn("Step 1", event.text)

    def test_no_api_key_is_reported_when_the_advisor_is_made(self):
        import os
        from unittest import mock
        from jarvis_loop.model import GeminiAdvisor
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("jarvis_loop.live.make_advisor",
                                                                    side_effect=lambda model=None: GeminiAdvisor(model)):
            with self.assertRaises(RuntimeError):
                GeminiAdvisor()
            with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
                self.assertEqual(demo_main(["--gemini"]), 2)
        self.assertIn("GEMINI_API_KEY", err.getvalue())


class GateAndOutputTests(unittest.TestCase):
    def test_gate_keeps_frames_from_the_detector(self):
        class Closed:
            def update(self, frame):
                return False

        h = Harness(gate=Closed())
        h.engine.start(0.0)
        self.assertEqual(h.show(h.through(1), n=10), [])
        self.assertEqual(h.engine.pipeline.step, 1)

    def test_broken_output_does_not_stop_the_others(self):
        seen = []

        def broken(event):
            raise RuntimeError("screen unplugged")

        h = Harness(outputs=[broken, seen.append])
        with redirect_stderr(io.StringIO()) as err:
            events = h.engine.start(0.0)
        self.assertEqual(seen, events)
        self.assertIn("screen unplugged", err.getvalue())

    def test_console_output(self):
        lines = []
        out = ConsoleOutput(say=lines.append)
        out(LoopEvent("status", 1.0, 1, status="correct"))
        out(LoopEvent("user", 2.0, 1, "hi"))
        out(LoopEvent("advice", 2.0, 1, "Do X.", trigger="speech", source="rules"))
        self.assertEqual(lines, ["[   2.0s] YOU:    hi", "[   2.0s] JARVIS: Do X.   [speech, rules]"])
        ConsoleOutput(verbose=True, say=lines.append)(LoopEvent("status", 1.0, 1, status="correct"))
        self.assertIn("step 1 correct", lines[-1])

    def test_jsonl_log_drops_empty_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "loop.jsonl"
            log = JsonlLog(str(path))
            log(LoopEvent("step", 0.0, 1, "Step 1"))
            log(LoopEvent("status", 1.0, 1, status="correct", timings_ms={"vision": 2.0}))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(rows[0], {"kind": "step", "t": 0.0, "step": 1, "text": "Step 1"})
        self.assertEqual(rows[1]["timings_ms"], {"vision": 2.0})


class FallbackTests(unittest.TestCase):
    def test_without_result_uses_the_step_text(self):
        build = load()
        request = AdviceRequest(build, build.steps[0], "idle")
        self.assertEqual(fallback_advice(request), f"Step 1: {build.steps[0].instruction}")


class DemoTests(unittest.TestCase):
    def test_script_covers_every_trigger_on_every_example(self):
        for name in ("tiny_tower", "stacked_bricks", "led_circuit"):
            with self.subTest(build=name):
                build = load(name)
                events = []
                engine = LoopEngine(MonitorPipeline(SceneDetector(), build), outputs=[events.append], idle_after=10)
                run(build, script(build, idle_wait=11), engine)
                self.assertTrue(engine.finished)
                self.assertEqual(events[-1].kind, "finished")
                triggers = {e.trigger for e in events if e.kind == "advice"}
                self.assertEqual(triggers, {"vision", "speech", "idle"})
                steps = [e.step for e in events if e.kind == "step"]
                self.assertEqual(steps, [s.index for s in build.steps])

    def test_mistaken_moves_entities_without_a_color(self):
        e = Entity(kind="wire", location=(1, 3), attributes={})
        self.assertEqual(mistaken(e).location, (2, 3))

    def test_main_writes_a_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "loop.jsonl"
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(demo_main(["--log", str(log)]), 0)
            self.assertIn("Build complete", out.getvalue())
            self.assertTrue(log.read_text().strip())

    def test_main_rejects_a_bad_build_file(self):
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(demo_main(["no/such/build.json"]), 2)
        self.assertIn("Could not read the build file", err.getvalue())

    def test_main_rejects_a_build_without_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.json"
            path.write_text(json.dumps({"build_id": "empty", "steps": []}))
            with redirect_stderr(io.StringIO()) as err:
                self.assertEqual(demo_main([str(path)]), 2)
        self.assertIn("numbered 1 to N", err.getvalue())


if __name__ == "__main__":
    unittest.main()
