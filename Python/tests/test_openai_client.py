"""OpenAI as the main model: the client, how it is chosen, and the loop using it."""
import base64
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from jarvis_loop import LoopEngine
from jarvis_loop.model import GeminiAdvisor
from jarvis_loop.plan import GeminiStepJudge, PlanPipeline, load_plan
from jarvis_loop.openai_client import OpenAIClient, OpenAIError
from jarvis_loop.providers import main_provider, make_client
from jarvis_vision.llm_guidance import query_llm

PLAN = Path(__file__).resolve().parent.parent / "examples" / "instructions" / "paper_airplane.json"


def reply(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


class Recorder:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, url, headers, body):
        self.calls.append((url, headers, body))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class ClientTests(unittest.TestCase):
    def test_complete_sends_the_prompt_and_returns_the_text(self):
        transport = Recorder(reply('{"feedback": "Turn it around."}'))
        client = OpenAIClient(api_key="sk-test", model="some-model", transport=transport)
        self.assertEqual(client.complete("Say something as JSON."), '{"feedback": "Turn it around."}')
        url, headers, body = transport.calls[0]
        self.assertEqual(url, "https://api.openai.com/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer sk-test")
        self.assertEqual(body["model"], "some-model")
        self.assertEqual(body["messages"], [{"role": "user", "content": "Say something as JSON."}])
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertNotIn("temperature", body)

    def test_image_question_sends_the_photo_inline(self):
        transport = Recorder(reply('{"state": "done"}'))
        client = OpenAIClient(api_key="k", transport=transport)
        self.assertEqual(client.ask_about_image(b"\xff\xd8JPEG", "image/jpeg", "Is it done?"), '{"state": "done"}')
        text, image = transport.calls[0][2]["messages"][0]["content"]
        self.assertEqual(text, {"type": "text", "text": "Is it done?"})
        prefix, data = image["image_url"]["url"].split(",", 1)
        self.assertEqual(prefix, "data:image/jpeg;base64")
        self.assertEqual(base64.b64decode(data), b"\xff\xd8JPEG")

    def test_settings_come_from_the_environment(self):
        env = {"OPENAI_API_KEY": "sk-env", "OPENAI_MODEL": "env-model", "OPENAI_BASE_URL": "https://example.test/v1/"}
        with mock.patch.dict(os.environ, env, clear=True):
            transport = Recorder(reply("{}x"))
            client = OpenAIClient(transport=transport)
            client.complete("p")
        self.assertEqual((client.api_key, client.model), ("sk-env", "env-model"))
        self.assertEqual(transport.calls[0][0], "https://example.test/v1/chat/completions")

    def test_busy_server_is_retried_and_a_bad_key_is_not(self):
        waits = []
        transport = Recorder(OpenAIError("HTTP 429", 429), reply("ok"))
        client = OpenAIClient(api_key="k", transport=transport, retries=1, sleep=waits.append)
        self.assertEqual(client.complete("p"), "ok")
        self.assertEqual((len(transport.calls), waits), (2, [1.0]))

        transport = Recorder(OpenAIError("HTTP 401: bad key", 401), reply("never"))
        with self.assertRaises(OpenAIError):
            OpenAIClient(api_key="k", transport=transport, sleep=waits.append).complete("p")
        self.assertEqual(len(transport.calls), 1)

    def test_no_key_and_unusable_replies_are_errors(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                OpenAIClient(transport=Recorder()).complete("p")
        self.assertIn("OPENAI_API_KEY", str(ctx.exception))
        for bad in ({}, {"choices": []}, reply(""), reply(None)):
            with self.assertRaises(OpenAIError):
                OpenAIClient(api_key="k", transport=Recorder(bad)).complete("p")


class ProviderTests(unittest.TestCase):
    def provider(self, **env):
        with mock.patch.dict(os.environ, env, clear=True):
            return main_provider()

    def test_which_service_is_the_main_model(self):
        self.assertEqual(self.provider(), "gemini")
        self.assertEqual(self.provider(GEMINI_API_KEY="g"), "gemini")
        self.assertEqual(self.provider(OPENAI_API_KEY="o"), "openai")
        self.assertEqual(self.provider(GEMINI_API_KEY="g", OPENAI_API_KEY="o"), "gemini")
        self.assertEqual(self.provider(GEMINI_API_KEY="g", OPENAI_API_KEY="o", JARVIS_MAIN_PROVIDER="OpenAI"), "openai")
        self.assertEqual(self.provider(OPENAI_API_KEY="o", JARVIS_MAIN_PROVIDER="gemini"), "gemini")
        with self.assertRaises(RuntimeError):
            self.provider(JARVIS_MAIN_PROVIDER="claude")

    def test_make_client_follows_it(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "o", "OPENAI_MODEL": "m"}, clear=True):
            client = make_client()
            self.assertIsInstance(client, OpenAIClient)
            self.assertEqual((client.model, client.retries), ("m", 1))
            self.assertEqual(make_client("other").model, "other")
        with mock.patch.dict(os.environ, {"JARVIS_MAIN_PROVIDER": "openai"}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                make_client()
        self.assertIn("OPENAI_API_KEY", str(ctx.exception))
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                make_client()
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))
        self.assertIn("OPENAI_API_KEY", str(ctx.exception))


class LoopTests(unittest.TestCase):
    """The loop's advisor and step judge running on the OpenAI client."""

    def test_step_is_judged_and_advice_is_worded_through_openai(self):
        judge_reply = json.dumps({"state": "mistake", "confidence": 0.9, "seen": "A sheet folded across.",
                                  "problem": "Folded across the width", "fix": None})   # no fix: the advisor words it
        transport = Recorder(reply(judge_reply), reply('{"feedback": "Unfold it and fold the long way."}'))
        client = OpenAIClient(api_key="k", model="vision-model", transport=transport)
        plan = load_plan(str(PLAN))
        events = []
        engine = LoopEngine(PlanPipeline(plan, GeminiStepJudge(client), min_interval=0.0),
                            GeminiAdvisor(client=client), outputs=[events.append])
        engine.start(0.0)
        engine.on_frame(b"\xff\xd8photo", 1.0)

        advice = events[-1]
        self.assertEqual((advice.kind, advice.text, advice.source),
                         ("advice", "Unfold it and fold the long way.", "vision-model"))
        judge_call, advice_call = (c[2]["messages"][0]["content"] for c in transport.calls)
        self.assertIn(plan.steps[0].expected_result, judge_call[0]["text"])       # photo + step to the judge
        self.assertTrue(judge_call[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertIn("- Mistake: Folded across the width", advice_call)           # its verdict to the advisor

    def test_query_llm_reads_the_feedback(self):
        client = OpenAIClient(api_key="k", transport=Recorder(reply('{"feedback": "Keep going."}')))
        self.assertEqual(query_llm("prompt", client=client), "Keep going.")


if __name__ == "__main__":
    unittest.main()
