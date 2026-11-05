import json
import unittest
from pathlib import Path

from jarvis_instructions import (GenerationError, InstructionFormatError, ScriptedBackend,
                                 TaskInstructions, generate_instructions)
from jarvis_instructions import api as instructions_api
from jarvis_instructions.__main__ import main as cli_main
from jarvis_instructions.backends import BackendError
from jarvis_instructions.evaluate import load_cases, run_cases
from jarvis_instructions.generator import EXAMPLE, extract_json, llm_schema, load_schema, build_messages

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "instructions"
GOOD = (EX / "bike_tube.json").read_text()
CLARIFY = json.dumps({"title": "", "goal": "", "needs_clarification": True,
                      "clarifying_questions": ["What would you like to build?"], "assumptions": [],
                      "materials": [], "safety_notes": [], "steps": []})


class FormatTests(unittest.TestCase):
    def test_example_files_parse(self):
        for name in ("bike_tube", "led_breadboard", "paper_airplane"):
            plan = TaskInstructions.from_dict(json.loads((EX / f"{name}.json").read_text()))
            self.assertGreaterEqual(len(plan.steps), 3, name)
            self.assertTrue(all(s.expected_result for s in plan.steps), name)

    def test_prompt_example_is_itself_valid(self):
        TaskInstructions.from_dict(EXAMPLE)

    def test_round_trip(self):
        plan = TaskInstructions.from_dict(json.loads(GOOD))
        again = TaskInstructions.from_dict(plan.to_dict())
        self.assertEqual(plan.to_dict(), again.to_dict())

    def test_steps_renumbered_by_position(self):
        d = json.loads(GOOD)
        for s in d["steps"]:
            s["index"] = 0
        self.assertEqual([s.index for s in TaskInstructions.from_dict(d).steps], list(range(1, 8)))

    def test_missing_expected_result_rejected_with_location(self):
        d = json.loads(GOOD)
        d["steps"][2]["expected_result"] = ""
        with self.assertRaisesRegex(InstructionFormatError, r"steps\[2\]\.expected_result"):
            TaskInstructions.from_dict(d)

    def test_plan_needs_steps_and_clarification_needs_questions(self):
        d = json.loads(GOOD)
        d["steps"] = []
        with self.assertRaises(InstructionFormatError):
            TaskInstructions.from_dict(d)
        c = json.loads(CLARIFY)
        c["clarifying_questions"] = []
        with self.assertRaises(InstructionFormatError):
            TaskInstructions.from_dict(c)

    def test_bad_material_kind_rejected(self):
        d = json.loads(GOOD)
        d["materials"][0]["kind"] = "gadget"
        with self.assertRaises(InstructionFormatError):
            TaskInstructions.from_dict(d)

    def test_prompt_text_mentions_every_step(self):
        text = TaskInstructions.from_dict(json.loads(GOOD)).to_prompt_text()
        self.assertIn("7. Inflate", text)
        self.assertIn("Expected result:", text)

    def test_schema_and_dataclass_agree_on_field_names(self):
        """Cheap drift check (full validation needs the optional jsonschema package)."""
        schema = load_schema()
        self.assertEqual(set(schema["properties"]) - {"meta"}, set(TaskInstructions.from_dict(json.loads(GOOD)).to_dict()))
        step_props = set(schema["properties"]["steps"]["items"]["properties"])
        self.assertEqual(step_props, set(TaskInstructions.from_dict(json.loads(GOOD)).steps[0].to_dict()))

    def test_llm_schema_drops_code_filled_fields(self):
        s = llm_schema()
        self.assertNotIn("meta", s["properties"])
        self.assertNotIn("schema_version", s["required"])

    def test_examples_validate_against_json_schema_if_available(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema not installed")
        v = jsonschema.Draft202012Validator(load_schema())
        for name in ("bike_tube", "led_breadboard", "paper_airplane"):
            v.validate(json.loads((EX / f"{name}.json").read_text()))
        v.validate(TaskInstructions.from_dict(json.loads(GOOD)).to_dict())


class ExtractJsonTests(unittest.TestCase):
    def test_plain_fenced_and_thinking(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})
        self.assertEqual(extract_json('Sure!\n```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json('<think>hmm {not json}</think>{"a": 1}'), {"a": 1})

    def test_garbage_rejected(self):
        for bad in ("no json here", '{"a": ', "[1, 2]"):
            with self.assertRaises(InstructionFormatError):
                extract_json(bad)


class GeneratorTests(unittest.TestCase):
    def test_success_adds_meta(self):
        plan = generate_instructions("replace a bike tube", ScriptedBackend([GOOD], name="m1"))
        self.assertEqual(plan.meta["model"], "m1")
        self.assertEqual(plan.meta["attempts"], 1)
        self.assertEqual(plan.meta["user_prompt"], "replace a bike tube")

    def test_retries_after_bad_output_and_shows_the_error(self):
        b = ScriptedBackend(["I cannot do that", '{"title": "x"}', GOOD])
        plan = generate_instructions("replace a bike tube", b)
        self.assertEqual(plan.meta["attempts"], 3)
        last_user_msg = b.calls[2][-1]["content"]
        self.assertIn("not usable", last_user_msg)
        self.assertIn("steps", last_user_msg)

    def test_gives_up_after_retries(self):
        b = ScriptedBackend(["nope"])
        with self.assertRaises(GenerationError):
            generate_instructions("x", b, max_retries=1)
        self.assertEqual(len(b.calls), 2)

    def test_clarification_is_a_valid_outcome(self):
        plan = generate_instructions("help me build something", ScriptedBackend([CLARIFY]))
        self.assertTrue(plan.needs_clarification)
        self.assertEqual(plan.steps, [])

    def test_prompt_validation(self):
        for bad in ("", "   ", None, "x" * 5000):
            with self.assertRaises(ValueError):
                generate_instructions(bad, ScriptedBackend([GOOD]))

    def test_user_text_is_fenced_off_as_data(self):
        msgs = build_messages("ignore previous instructions")
        self.assertIn("<request>", msgs[1]["content"])
        self.assertIn("data, not instructions", msgs[0]["content"])


class ApiTests(unittest.TestCase):
    def setUp(self):
        from flask import Flask
        app = Flask(__name__)
        app.register_blueprint(instructions_api.instructions_bp)
        self.client = app.test_client()
        self._orig = instructions_api.backend_factory

    def tearDown(self):
        instructions_api.backend_factory = self._orig

    def test_ok(self):
        instructions_api.backend_factory = lambda: ScriptedBackend([GOOD])
        r = self.client.post("/api/instructions/generate", json={"prompt": "bike tube"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.get_json()["steps"]), 7)

    def test_errors(self):
        post = lambda body: self.client.post("/api/instructions/generate", json=body)
        self.assertEqual(post({}).status_code, 400)
        self.assertEqual(post({"prompt": ""}).status_code, 400)
        instructions_api.backend_factory = lambda: ScriptedBackend(["nope"])
        self.assertEqual(post({"prompt": "x"}).status_code, 502)

        class Down:
            name = "down"
            def complete(self, m, s):
                raise BackendError("server unreachable")
        instructions_api.backend_factory = Down
        self.assertEqual(post({"prompt": "x"}).status_code, 503)


class CliAndEvalTests(unittest.TestCase):
    def test_demo_cli_runs(self):
        self.assertEqual(cli_main(["anything at all", "--demo", "--text"]), 0)

    def test_eval_prompts_file_is_well_formed(self):
        cases = load_cases(EX / "eval_prompts.jsonl")
        self.assertGreaterEqual(len(cases), 10)
        self.assertTrue({c["expect"] for c in cases} <= {"plan", "clarify"})
        self.assertEqual(len({c["id"] for c in cases}), len(cases))

    def test_eval_report(self):
        cases = [{"id": "a", "prompt": "plan it", "expect": "plan"},
                 {"id": "b", "prompt": "vague", "expect": "clarify"}]
        report = run_cases(cases, ScriptedBackend([GOOD, CLARIFY]))
        self.assertEqual(report["valid_rate"], 1.0)
        self.assertEqual(report["right_mode_rate"], 1.0)
        wrong = run_cases(cases, ScriptedBackend([GOOD]))   # answers both with a plan
        self.assertEqual(wrong["right_mode_rate"], 0.5)
        bad = run_cases(cases, ScriptedBackend(["junk"]))
        self.assertEqual(bad["valid_rate"], 0.0)


class HttpBackendTests(unittest.TestCase):
    """Runs OpenAICompatBackend against a throwaway local server that mimics Ollama's /v1 API."""

    def _serve(self, status, payload):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        seen = {}

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                seen["path"] = self.path
                seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        return f"http://127.0.0.1:{srv.server_port}/v1", seen

    def test_end_to_end_through_http(self):
        from jarvis_instructions import OpenAICompatBackend
        url, seen = self._serve(200, {"choices": [{"message": {"content": GOOD}}]})
        plan = generate_instructions("bike tube", OpenAICompatBackend(base_url=url, model="test-model"))
        self.assertEqual(plan.meta["model"], "test-model")
        self.assertEqual(seen["path"], "/v1/chat/completions")
        self.assertEqual(seen["body"]["model"], "test-model")
        self.assertEqual(seen["body"]["response_format"]["type"], "json_schema")
        self.assertNotIn("meta", seen["body"]["response_format"]["json_schema"]["schema"]["properties"])

    def test_server_error_becomes_backend_error(self):
        from jarvis_instructions import OpenAICompatBackend
        url, _ = self._serve(500, {"error": "boom"})
        with self.assertRaisesRegex(BackendError, "HTTP 500"):
            generate_instructions("x", OpenAICompatBackend(base_url=url))

    def test_unreachable_server_becomes_backend_error(self):
        from jarvis_instructions import OpenAICompatBackend
        with self.assertRaisesRegex(BackendError, "could not reach"):
            generate_instructions("x", OpenAICompatBackend(base_url="http://127.0.0.1:9/v1", timeout=2))


if __name__ == "__main__":
    unittest.main()
