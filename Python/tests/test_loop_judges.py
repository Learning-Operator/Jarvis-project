"""Step judges and how they run: Ollama (fake transport), provider choice, token usage, background
model looks that never hold up a frame, and the model confirming or overruling the board check."""
import base64
import io
import json
import os
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import cv2
    import numpy as np

    from jarvis_circuit import load_circuit, to_task_instructions
    from jarvis_loop import LoopEngine
    from jarvis_loop.fastcheck import FastChecker
    from jarvis_loop.ollama import JUDGE_SCHEMA, OllamaStepJudge
    from jarvis_loop.plan import CROP_NOTE, GeminiStepJudge, PlanPipeline, load_plan
    from jarvis_loop.providers import judge_provider, make_step_judge
    from jarvis_loop.synth import SynthBoard
    from jarvis_vision.preprocess import FrameGate
except ImportError:
    cv2 = None

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "examples" / "instructions" / "paper_airplane.json"
CIRCUIT = ROOT / "examples" / "circuits" / "blink_led.json"


def ollama_reply(verdict, prompt_tokens=812, eval_tokens=40):
    return {"model": "m", "message": {"role": "assistant", "content": json.dumps(verdict)},
            "done": True, "prompt_eval_count": prompt_tokens, "eval_count": eval_tokens}


class Recorder:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, *args):
        self.calls.append(args)
        return self.answers.pop(0)


@unittest.skipIf(cv2 is None, "numpy or opencv not installed")
class OllamaTests(unittest.TestCase):
    def test_request_follows_the_ollama_chat_api(self):
        verdict = {"state": "mistake", "confidence": 0.8, "seen": "LED in d6", "problem": "one hole off",
                   "fix": "Move it left."}
        transport = Recorder(ollama_reply(verdict))
        judge = OllamaStepJudge(model="qwen-test", host="http://gpu:11434", transport=transport)
        plan = load_plan(str(PAPER))
        out = judge.judge(b"\xff\xd8jpeg", plan, 1)
        self.assertEqual((out["state"], out["fix"]), ("mistake", "Move it left."))
        url, body = transport.calls[0]
        self.assertEqual(url, "http://gpu:11434/api/chat")
        self.assertEqual(body["model"], "qwen-test")
        self.assertEqual(base64.b64decode(body["messages"][0]["images"][0]), b"\xff\xd8jpeg")
        self.assertIn(plan.steps[0].expected_result, body["messages"][0]["content"])
        self.assertEqual(body["format"], JUDGE_SCHEMA)
        self.assertEqual((body["think"], body["stream"], body["keep_alive"]), (False, False, "30m"))
        self.assertEqual(body["options"]["temperature"], 0)
        self.assertLessEqual(body["options"]["num_predict"], 300)
        self.assertEqual(judge.last_usage, {"input_tokens": 812, "output_tokens": 40})
        self.assertEqual(judge.name, "ollama:qwen-test")

    def test_model_and_host_from_the_environment_and_the_crop_prompt(self):
        with mock.patch.dict(os.environ, {"JARVIS_VISION_MODEL": "qwen-env", "OLLAMA_HOST": "0.0.0.0:11434"}, clear=True):
            transport = Recorder(ollama_reply({"state": "done", "confidence": 0.9, "seen": "x",
                                               "problem": None, "fix": None}))
            judge = OllamaStepJudge(transport=transport)
        judge.judge(b"\xff\xd8", load_plan(str(PAPER)), 1, crop=True)
        url, body = transport.calls[0]
        self.assertEqual((judge.model, url), ("qwen-env", "http://localhost:11434/api/chat"))
        self.assertIn(CROP_NOTE, body["messages"][0]["content"])

    def test_a_bad_reply_is_an_error(self):
        judge = OllamaStepJudge(transport=Recorder({"error": "model not found"}))
        with self.assertRaises(RuntimeError):
            judge.judge(b"\xff\xd8", load_plan(str(PAPER)), 1)


@unittest.skipIf(cv2 is None, "numpy or opencv not installed")
class ProviderTests(unittest.TestCase):
    def test_judge_provider(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(judge_provider(), "gemini")
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "o"}, clear=True):
            self.assertEqual(judge_provider(), "openai")
        with mock.patch.dict(os.environ, {"JARVIS_JUDGE_PROVIDER": "Ollama", "GEMINI_API_KEY": "g"}, clear=True):
            self.assertEqual(judge_provider(), "ollama")
        with mock.patch.dict(os.environ, {"JARVIS_JUDGE_PROVIDER": "claude"}, clear=True):
            with self.assertRaises(RuntimeError):
                judge_provider()

    def test_make_step_judge(self):
        with mock.patch.dict(os.environ, {"JARVIS_JUDGE_PROVIDER": "ollama", "JARVIS_JUDGE_CROP": "1"}, clear=True):
            judge = make_step_judge()
        self.assertIsInstance(judge, OllamaStepJudge)
        self.assertTrue(judge.use_crop)
        with mock.patch.dict(os.environ, {"JARVIS_JUDGE_PROVIDER": "openai", "OPENAI_API_KEY": "o"}, clear=True):
            judge = make_step_judge(model="gpt-x")
        self.assertIsInstance(judge, GeminiStepJudge)
        self.assertEqual((judge.name, judge.use_crop), ("gpt-x", False))
        with mock.patch.dict(os.environ, {"JARVIS_JUDGE_PROVIDER": "gemini"}, clear=True):
            with self.assertRaises(RuntimeError):
                make_step_judge()

    def test_token_usage_from_openai_and_gemini(self):
        from jarvis_loop.openai_client import OpenAIClient
        from jarvis_vision.gemini import GeminiRecognizer

        answer = json.dumps({"state": "done", "confidence": 0.9, "seen": "x", "problem": None, "fix": None})
        openai = OpenAIClient(api_key="k", transport=Recorder(
            {"choices": [{"message": {"content": answer}}], "usage": {"prompt_tokens": 900, "completion_tokens": 30}}))
        judge = GeminiStepJudge(client=openai)
        judge.judge(b"\xff\xd8", load_plan(str(PAPER)), 1)
        self.assertEqual(judge.last_usage, {"input_tokens": 900, "output_tokens": 30})

        gemini = GeminiRecognizer(api_key="k", transport=Recorder(
            {"candidates": [{"content": {"parts": [{"text": answer}]}}],
             "usageMetadata": {"promptTokenCount": 1100, "candidatesTokenCount": 25}}))
        judge = GeminiStepJudge(client=gemini)
        self.assertEqual(judge.judge(b"\xff\xd8", load_plan(str(PAPER)), 1)["state"], "done")
        self.assertEqual(judge.last_usage, {"input_tokens": 1100, "output_tokens": 25})


class HeldRunner:
    """Keeps jobs until the test runs them, like a slow model on another thread."""

    def __init__(self):
        self.jobs = []

    def submit(self, job):
        self.jobs.append(job)


class Judge:
    name = "vision-test"

    def __init__(self, reply):
        self.reply, self.calls, self.crops = reply, 0, []

    def judge(self, frame, plan, step, crop=False):
        self.calls += 1
        self.crops.append(crop)
        return dict(self.reply)


@unittest.skipIf(cv2 is None, "numpy or opencv not installed")
class BackgroundTests(unittest.TestCase):
    def make(self, reply, fast=True, use_crop=False):
        self.scene = SynthBoard(seed=21)
        plan = to_task_instructions(load_circuit(CIRCUIT))
        self.judge = Judge(reply)
        self.judge.use_crop = use_crop
        self.runner = HeldRunner()
        checker = FastChecker.for_plan(plan, self.scene.grid()) if fast else None
        self.pipeline = PlanPipeline(plan, self.judge, gate=FrameGate(still_frames=2), fast=checker,
                                     runner=self.runner, min_interval=0.0)
        self.events = []
        self.engine = LoopEngine(self.pipeline, None, outputs=[self.events.append])
        self.engine.start(0.0)
        self.t, self.seed = 0.0, 0

    def settle(self, parts):
        out = []
        for k in range(4):
            self.seed += 1
            self.t += 0.25
            frame = self.scene.frame(parts, seed=self.seed)
            if k == 0:
                cv2.circle(frame, (320, 240), 120, (120, 160, 220), -1)
            out += self.engine.on_frame(frame, self.t)
        return out

    def finish(self, job):
        from jarvis_loop.background import InlineRunner

        got = []
        InlineRunner(lambda j, v, e: got.extend(self.engine.on_judgement(j, v, e, self.t))).submit(job)
        return got

    def test_model_look_does_not_block_and_its_answer_comes_back_later(self):
        self.make({"state": "done", "confidence": 0.9, "seen": "resistor in place"}, fast=False)
        self.assertEqual(self.settle([]), [])                  # the model was asked, nothing waited for it
        self.assertEqual((len(self.runner.jobs), self.judge.calls), (1, 0))
        events = self.finish(self.runner.jobs.pop())
        self.assertEqual([e.kind for e in events], ["status", "step"])
        self.assertIn("model", events[0].timings_ms)
        self.assertIn("settle_to_event", events[0].timings_ms)

    def test_stale_answers_are_dropped(self):
        self.make({"state": "mistake", "confidence": 0.9, "seen": "?", "problem": "p", "fix": "f"}, fast=False)
        self.settle([])
        job = self.runner.jobs.pop()
        self.engine.confirm_step(self.t)                       # the user moved on meanwhile
        self.assertEqual(self.finish(job), [])

    def test_the_model_confirms_a_board_check_mistake_on_the_labelled_crop(self):
        self.make({"state": "mistake", "confidence": 0.9, "seen": "resistor one hole off"}, use_crop=True)
        self.settle([])
        self.finish(self.runner.jobs.pop())                    # first look: the model's job
        out = self.settle([{"kind": "resistor", "holes": ["c1", "c6"]}])
        self.assertEqual([e.text for e in out if e.kind == "advice"], ["Move the resistor leg one hole left, to c5."])
        job = self.runner.jobs.pop()
        self.assertEqual((job.kind, job.fast_status), ("confirm", "incorrect"))
        log = self.finish(job)
        self.assertEqual(self.judge.crops[-1], True)
        self.assertEqual([(e.kind, e.source) for e in log], [("status", "model check")])
        self.assertIn("agrees", log[0].detail)
        self.assertTrue(self.pipeline.last_confirmation["agrees"])

    def test_the_model_can_overrule_a_board_check_mistake(self):
        self.make({"state": "in_progress", "confidence": 0.9, "seen": "empty board"})
        self.settle([])
        self.finish(self.runner.jobs.pop())
        self.judge.reply = {"state": "done", "confidence": 0.95, "seen": "resistor fine"}
        self.settle([{"kind": "resistor", "holes": ["c1", "c6"]}])
        events = self.finish(self.runner.jobs.pop())
        self.assertEqual([e.kind for e in events], ["status", "step"])
        self.assertEqual(self.pipeline.step, 2)

    def test_a_failing_background_model_is_one_warning(self):
        self.make({}, fast=False)
        self.settle([])
        job = self.runner.jobs.pop()
        job.run = lambda: (_ for _ in ()).throw(RuntimeError("Ollama is not running"))
        events = self.finish(job)
        self.assertEqual([e.kind for e in events], ["warning"])
        self.assertFalse(self.pipeline._pending)


@unittest.skipIf(cv2 is None, "numpy or opencv not installed")
class ApiBackgroundTests(unittest.TestCase):
    def setUp(self):
        from flask import Flask

        from jarvis_loop import api

        self.api = api
        self.release = threading.Event()
        test = self

        class SlowJudge:
            name = "slow-test"

            def judge(self, frame, plan, step, crop=False):
                test.release.wait(5)
                return {"state": "done", "confidence": 0.99, "seen": "done", "step_action":"next", "direction_verified":True,
                        "checks":[{"feature":"target","visible":True,"satisfied":True,"evidence":"target visible"}]}

        for p in (mock.patch.object(api, "judge_factory", lambda: SlowJudge()),
                  mock.patch.object(api, "advisor_factory", lambda: None),
                  mock.patch.object(api, "background_judging", True),
                  mock.patch.dict(api._sessions, {}, clear=True)):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.release.set)
        app = Flask(__name__)
        app.register_blueprint(api.loop_bp)
        self.client = app.test_client()

    def frame(self, sid, look=False):
        img = np.full((120, 160, 3), 128, np.uint8)
        data = cv2.imencode(".png", img)[1].tobytes()
        form = {"frame": (io.BytesIO(data), "f.png")}
        if look:
            form["check"] = "1"
        return self.client.post(f"/api/loop/sessions/{sid}/frame", content_type="multipart/form-data", data=form)

    def test_frame_post_does_not_wait_and_the_answer_arrives_with_a_later_response(self):
        plan = json.loads(PAPER.read_text(encoding="utf-8"))
        sid = self.client.post("/api/loop/sessions", json={"plan": plan}).get_json()["id"]
        t0 = time.perf_counter()
        r = self.frame(sid, look=True).get_json()             # "look now": the model is asked
        self.assertLess(time.perf_counter() - t0, 2.0)          # the judge is still blocked
        self.assertEqual(r["events"], [])
        session = self.api._sessions[sid]
        session.pipeline.completion_confirmations=1
        session.pipeline._step_entered_at=-10
        self.release.set()
        deadline = time.time() + 5
        while time.time() < deadline and len(session.events) <= session.delivered:
            time.sleep(0.01)
        r = self.frame(sid).get_json()                          # the next frame POST carries it
        self.assertTrue(r["state"]["completion"]["pending"])
        self.assertEqual(r["state"]["step"],1)
        committed=self.client.post(f"/api/loop/sessions/{sid}/advance",json={"step":1}).get_json()
        self.assertEqual(committed["state"]["step"],2)
        self.assertIn("Step 2 of",committed["events"][-1]["text"])
        again = self.frame(sid).get_json()
        self.assertEqual(again["events"], [])


if __name__ == "__main__":
    unittest.main()
