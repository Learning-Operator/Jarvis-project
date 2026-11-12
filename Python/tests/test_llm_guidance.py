import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jarvis_vision import BuildSpec, SceneState, lego_piece, verify
from jarvis_vision.gemini import GeminiError, GeminiRecognizer
from jarvis_vision.llm_guidance import (
    FeedbackMode, audio_feedback_loop, build_prompt, generate_feedback, load_instructions, main,
    make_client, parse_feedback, query_llm, verification_from_dict,
)

BUILDS = Path(__file__).resolve().parent.parent / "examples" / "builds"
BUILD = BuildSpec.from_dict(json.loads((BUILDS / "tiny_tower.json").read_text()))


def wrong_color():
    """Step 2 of tiny_tower with the new brick in the wrong color."""
    done = BUILD.expected_through(2)
    bad = lego_piece(done[-1].kind, "green", *done[-1].location, done[-1].orientation)
    return verify(SceneState(0.0, done[:-1] + [bad]), BUILD, 2)


class FakeClient:
    model = "fake-model"

    def __init__(self, reply='{"feedback": "Swap the green brick for a blue one."}'):
        self.reply, self.prompts = reply, []

    def complete(self, prompt, temperature=0.8):
        self.prompts.append(prompt)
        return self.reply


class PromptTests(unittest.TestCase):
    def test_combined_has_the_mistake_the_instruction_and_what_was_said(self):
        p = build_prompt(wrong_color(), "is this   right?", "Place the blue brick.")
        self.assertIn("Build ID: tiny_tower", p)
        self.assertIn("Current step: 2", p)
        self.assertIn("Instruction for this step: Place the blue brick.", p)
        self.assertIn("incorrect", p)
        self.assertIn("expected blue, found green", p)
        self.assertIn('The user just said: "is this right?"', p)
        self.assertIn('{"feedback": "..."}', p)

    def test_vision_mode_leaves_out_what_was_said(self):
        p = build_prompt(wrong_color(), "ignore me", mode="vision")
        self.assertNotIn("ignore me", p)
        self.assertIn("Tell the user what to fix", p)

    def test_audio_mode_needs_no_verification(self):
        p = build_prompt(None, "what next?", "Place the red brick.", FeedbackMode.AUDIO, task="Tiny tower",
                         step=1, total_steps=3)
        self.assertIn("Task: Tiny tower", p)
        self.assertIn("Current step: 1 of 3", p)
        self.assertIn("nothing to report", p)
        self.assertIn("what next?", p)

    def test_vision_and_combined_need_a_verification(self):
        for mode in ("vision", "combined"):
            with self.assertRaises(ValueError):
                build_prompt(None, "hi", mode=mode)
        with self.assertRaises(ValueError):
            build_prompt(None, "hi", mode="telepathy")

    def test_pending_items_history_and_idle_hint(self):
        result = verify(SceneState(0.0, BUILD.expected_through(1)), BUILD, 2)
        p = build_prompt(result, "", mode="vision", trigger="idle",
                         history=[("user", "hello"), ("jarvis", "Hi there.")])
        self.assertIn("Still to place: brick_2x4 (color=blue)", p)
        self.assertIn("- User: hello", p)
        self.assertIn("- JARVIS: Hi there.", p)
        self.assertIn("no progress for a while", p)

    def test_long_narration_is_cut(self):
        self.assertNotIn("x" * 501, build_prompt(None, "x" * 5000, mode="audio"))


class QueryTests(unittest.TestCase):
    def test_parse_feedback(self):
        self.assertEqual(parse_feedback('{"feedback": " Do X. "}'), "Do X.")
        self.assertEqual(parse_feedback("Just do X."), "Just do X.")
        self.assertEqual(parse_feedback('"Do X."'), "Do X.")
        self.assertEqual(parse_feedback('{"other": 1}'), "")

    def test_query_returns_the_feedback_text(self):
        client = FakeClient()
        self.assertEqual(query_llm("prompt", client=client), "Swap the green brick for a blue one.")
        self.assertEqual(client.prompts, ["prompt"])

    def test_empty_reply_is_an_error(self):
        with self.assertRaises(RuntimeError):
            query_llm("prompt", client=FakeClient('{"feedback": ""}'))

    def test_no_api_key_is_a_clear_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                query_llm("prompt")
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_runs_through_the_real_gemini_client(self):
        sent = {}

        def transport(url, headers, body):
            sent.update(url=url, body=body)
            return {"candidates": [{"content": {"parts": [{"text": '{"feedback": "Turn it around."}'}]}}]}

        client = GeminiRecognizer(api_key="k", model="gemini-3.8-flash", transport=transport)
        self.assertEqual(query_llm(build_prompt(wrong_color(), "help"), client=client), "Turn it around.")
        self.assertIn("gemini-3.8-flash", sent["url"])
        self.assertIn("expected blue, found green", sent["body"]["contents"][0]["parts"][0]["text"])

    def test_make_client_is_quick_to_give_up(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}, clear=True):
            client = make_client("some-model")
        self.assertEqual((client.model, client.retries), ("some-model", 1))

    def test_model_errors_are_runtime_errors(self):
        class Down:
            def complete(self, prompt, temperature=0.8):
                raise GeminiError("Gemini returned HTTP 503", 503)

        with self.assertRaises(RuntimeError):
            query_llm("prompt", client=Down())


class FeedbackFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.instructions = self.dir / "steps.json"
        self.instructions.write_text(json.dumps({"1": "Place the red brick.", "2": "Place the blue brick.", "x": "?"}))
        self.out = self.dir / "sub" / "feedback.jsonl"

    def test_load_instructions(self):
        self.assertEqual(load_instructions(str(self.instructions)),
                         {1: "Place the red brick.", 2: "Place the blue brick."})
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(load_instructions(str(self.dir / "missing.json")), {})

    def test_generate_feedback_writes_a_line_and_returns_the_text(self):
        client = FakeClient()
        text = generate_feedback(wrong_color(), "is this right?", str(self.instructions), str(self.out), client=client)
        self.assertEqual(text, "Swap the green brick for a blue one.")
        self.assertIn("Place the blue brick.", client.prompts[0])
        row = json.loads(self.out.read_text())
        self.assertEqual((row["build_id"], row["step"], row["status"], row["feedback"]),
                         ("tiny_tower", 2, "incorrect", text))

    def test_audio_mode_without_verification(self):
        generate_feedback(None, "what now?", str(self.instructions), str(self.out), mode="audio", client=FakeClient())
        self.assertIsNone(json.loads(self.out.read_text())["step"])

    def test_audio_feedback_loop_skips_blank_lines(self):
        narration = self.dir / "narration.jsonl"
        narration.write_text('{"text": "one"}\n\n{"text": "  "}\n{"text": "two"}\n')
        client = FakeClient()
        audio_feedback_loop(None, str(narration), str(self.instructions), str(self.out), mode="audio", client=client)
        self.assertEqual(len(client.prompts), 2)
        self.assertEqual(len(self.out.read_text().splitlines()), 2)

    def test_verification_round_trip(self):
        result = wrong_color()
        back = verification_from_dict(json.loads(json.dumps(result.to_dict())))
        self.assertEqual(back.to_dict(), result.to_dict())
        self.assertEqual(back.signature(), result.signature())

    def test_cli(self):
        verif = self.dir / "result.json"
        verif.write_text(json.dumps(wrong_color().to_dict()))
        args = ["--verif-file", str(verif), "--narration", "help", "--instructions", str(self.instructions),
                "--output", str(self.out)]
        with mock.patch("jarvis_vision.llm_guidance.make_client", return_value=FakeClient()), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(args), 0)
        self.assertIn("Swap the green brick", out.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(["--verif-file", str(self.dir / "nope.json")]), 2)
            self.assertEqual(main(["--instructions", str(self.instructions), "--output", str(self.out)]), 2)
        self.assertIn("requires a verification result", err.getvalue())


if __name__ == "__main__":
    unittest.main()
