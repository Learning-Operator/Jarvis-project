"""Recognizing parts with a local Qwen (Ollama) or OpenAI instead of Gemini: JARVIS_RECOGNIZER."""
import io
import json
import os
import unittest
from unittest import mock

from jarvis_loop.ollama import OllamaClient, OllamaError
from jarvis_vision.gemini import GeminiError, GeminiRecognizer
from jarvis_vision.recognizers import ClientRecognizer, make_recognizer, recognizer_provider

REPLY = json.dumps({"hand_present": False, "items": [
    {"kind": "brick_2x4", "attributes": {"color": "red"}, "count": 2, "confidence": 0.9},
    {"kind": "brick_2x2", "attributes": {"color": "blue"}, "count": 1, "confidence": 0.8},
]})


def ollama_transport(content, calls=None):
    def send(url, body):
        if calls is not None:
            calls.append((url, body))
        return {"message": {"content": content}, "prompt_eval_count": 700, "eval_count": 60}
    return send


class ProviderTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ)
        p.start()
        self.addCleanup(p.stop)
        os.environ.pop("JARVIS_RECOGNIZER", None)

    def test_default_is_gemini(self):
        self.assertEqual(recognizer_provider(), "gemini")
        self.assertIsInstance(make_recognizer(), GeminiRecognizer)

    def test_ollama_needs_no_key(self):
        os.environ["JARVIS_RECOGNIZER"] = "Ollama"
        os.environ["JARVIS_VISION_MODEL"] = "qwen3-vl:8b"
        r = make_recognizer()
        self.assertIsInstance(r, ClientRecognizer)
        self.assertTrue(r.api_key)
        self.assertEqual(r.model, "ollama:qwen3-vl:8b")

    def test_openai_without_key_has_no_key(self):
        os.environ["JARVIS_RECOGNIZER"] = "openai"
        os.environ.pop("OPENAI_API_KEY", None)
        self.assertFalse(make_recognizer().api_key)

    def test_unknown(self):
        os.environ["JARVIS_RECOGNIZER"] = "yolo"
        with self.assertRaises(RuntimeError):
            make_recognizer()


class ClientRecognizerTests(unittest.TestCase):
    def test_recognizes_with_the_gemini_prompt_and_parser(self):
        calls = []
        r = ClientRecognizer(OllamaClient(model="qwen2.5vl:7b", transport=ollama_transport(REPLY, calls)), "ollama")
        rec = r.recognize(b"IMG", "image/jpeg", vocabulary=["brick_2x4", "brick_2x2"])
        self.assertEqual({o.kind for o in rec.observations}, {"brick_2x4", "brick_2x2"})
        url, body = calls[0]
        self.assertTrue(url.endswith("/api/chat"))
        self.assertEqual(body["format"], "json")
        self.assertEqual(body["messages"][0]["images"], ["SU1H"])   # base64 of b"IMG"
        self.assertIn("brick_2x4", body["messages"][0]["content"])
        self.assertEqual(r.stats["calls"], 1)
        self.assertEqual(r.last_usage, {"input_tokens": 700, "output_tokens": 60})
        self.assertIsNotNone(r.last_ms)

    def test_errors_become_gemini_errors(self):
        def down(url, body):
            raise OllamaError("could not reach Ollama")
        r = ClientRecognizer(OllamaClient(transport=down), "ollama")
        with self.assertRaises(GeminiError) as ctx:
            r.recognize(b"IMG")
        self.assertIn("could not reach Ollama", ctx.exception.friendly())
        r = ClientRecognizer(OllamaClient(transport=ollama_transport("not json")), "ollama")
        with self.assertRaises(GeminiError):
            r.recognize(b"IMG")

    def test_complete_ignores_gemini_only_arguments(self):
        r = ClientRecognizer(OllamaClient(transport=ollama_transport('{"a": 1}')), "ollama")
        self.assertEqual(r.complete("hi", temperature=0.2, system_instruction="x"), '{"a": 1}')


class ApiTests(unittest.TestCase):
    def setUp(self):
        try:
            from flask import Flask
        except ImportError:
            self.skipTest("flask not installed")
        from jarvis_vision.api import vision_bp
        p = mock.patch.dict(os.environ, {"JARVIS_RECOGNIZER": "ollama"})
        p.start()
        self.addCleanup(p.stop)
        app = Flask(__name__)
        app.register_blueprint(vision_bp)
        self.client = app.test_client()

    def test_recognize_route_uses_the_local_model(self):
        with mock.patch("jarvis_loop.ollama._http_post", lambda url, body, timeout: ollama_transport(REPLY)(url, body)):
            r = self.client.post("/api/vision/recognize", data={"file": (io.BytesIO(b"IMG"), "pile.jpg")},
                                 content_type="multipart/form-data")
        self.assertEqual(r.status_code, 200, r.get_json())
        body = r.get_json()
        self.assertEqual({i["kind"] for i in body["items"]}, {"brick_2x4", "brick_2x2"})
        self.assertIn("ollama:", json.dumps(body["trace"]))


if __name__ == "__main__":
    unittest.main()
