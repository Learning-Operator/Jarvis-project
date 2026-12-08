import json, struct, unittest
from flask import Flask
from jarvis_audio.api import audio_bp
from jarvis_audio import speech
from jarvis_vision.gemini import GeminiRecognizer, GeminiError


def wav(seconds=1, rate=16000):
    n = seconds * rate
    hdr = (b"RIFF" + struct.pack("<I", 36 + n * 2) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
           + b"data" + struct.pack("<I", n * 2))
    return hdr + b"\x00\x00" * n


def fake(texts, seen=None):
    it = iter(texts)

    def transport(url, headers, body):
        if seen is not None:
            seen.append(body)
        t = next(it)
        if isinstance(t, Exception):
            raise t
        return {"candidates": [{"content": {"parts": [{"text": t}]}}]}
    c = GeminiRecognizer(api_key="k", transport=transport, retries=0)
    c.fallback_model = None          # tests must not depend on GEMINI_FALLBACK_MODEL in the environment
    return c


class Api(unittest.TestCase):
    def app(self, client):
        a = Flask(__name__); a.config["AUDIO_CLIENT"] = client; a.register_blueprint(audio_bp)
        return a.test_client()

    def test_transcribe_sends_inline_audio(self):
        seen = []
        c = self.app(fake(["move the wire"], seen))
        r = c.post("/api/audio/transcribe", data=wav(), content_type="audio/wav")
        self.assertEqual(r.get_json(), {"text": "move the wire"})
        part = seen[0]["contents"][0]["parts"][1]["inline_data"]
        self.assertEqual(part["mime_type"], "audio/wav")

    def test_ask_chains_transcribe_and_short_reply(self):
        c = self.app(fake([json.dumps({"heard": "where does the red wire go", "reply": "Row ten, next to the LED. Then press it in firmly."})]))
        j = c.post("/api/audio/ask", data=wav(), content_type="audio/wav").get_json()
        self.assertEqual(j["text"], "where does the red wire go")
        self.assertEqual(j["reply"], "Row ten, next to the LED. Then press it in firmly.")

    def test_one_model_call_per_question(self):
        seen = []
        c = self.app(fake([json.dumps({"heard": "hi", "reply": "Hello."})], seen))
        c.post("/api/audio/ask", data=wav(), content_type="audio/wav")
        self.assertEqual(len(seen), 1)

    def test_silence_returns_empty_without_reply_call(self):
        c = self.app(fake([GeminiError("Gemini's answer had no text (finish reason: STOP)")]))
        j = c.post("/api/audio/ask", data=wav(), content_type="audio/wav").get_json()
        self.assertEqual(j, {"text": "", "reply": ""})

    def test_rejects_empty_and_bad_type(self):
        c = self.app(fake([]))
        self.assertEqual(c.post("/api/audio/transcribe", data=b"", content_type="audio/wav").status_code, 400)
        self.assertEqual(c.post("/api/audio/transcribe", data=b"x", content_type="video/webm").status_code, 400)

    def test_model_failure_is_502_with_friendly_text(self):
        c = self.app(fake([GeminiError("x", 503)]))
        r = c.post("/api/audio/transcribe", data=wav(), content_type="audio/wav")
        self.assertEqual(r.status_code, 502)
        self.assertIn("overloaded", r.get_json()["error"])

    def test_correction(self):
        c = self.app(fake([]))
        r = c.post("/api/audio/correction", json={"move": {"thing": "wire", "direction": "left"}})
        self.assertEqual(r.get_json()["say"], "Move that wire one hole to the left.")
        r = c.post("/api/audio/correction", json={"move": {"thing": "wire", "direction": "nope"}})
        self.assertEqual(r.status_code, 400)

    def test_context_reaches_prompt_and_detail_allows_longer(self):
        seen = []
        c = self.app(fake(["A. B. C."], seen))
        c.post("/api/audio/reply", json={"question": "explain why", "context": "red wire at row 9"})
        self.assertIn("red wire at row 9", seen[0]["contents"][0]["parts"][0]["text"])

    def test_conversation_remembers_earlier_turns(self):
        seen = []
        c = self.app(fake([json.dumps({"heard": "where does the red wire go", "reply": "Row ten."}), json.dumps({"heard": "and the black one", "reply": "Row eleven."})], seen))
        c.post("/api/audio/ask?sid=a", data=wav(), content_type="audio/wav")
        c.post("/api/audio/ask?sid=a", data=wav(), content_type="audio/wav")
        last = seen[1]["contents"][0]["parts"][0]["text"]
        self.assertIn("You: Row ten.", last)
        self.assertIn("They: where does the red wire go", last)

    def test_sessions_are_separate(self):
        seen = []
        c = self.app(fake([json.dumps({"heard": "hi", "reply": "Hello."}), json.dumps({"heard": "again", "reply": "Yes."})], seen))
        c.post("/api/audio/ask?sid=a", data=wav(), content_type="audio/wav")
        c.post("/api/audio/ask?sid=b", data=wav(), content_type="audio/wav")
        self.assertNotIn("Hello.", seen[1]["contents"][0]["parts"][0]["text"])

    def test_wav_seconds(self):
        self.assertAlmostEqual(speech.wav_seconds(wav(2)), 2.0, places=2)
        self.assertIsNone(speech.wav_seconds(b"nope"))


if __name__ == "__main__":
    unittest.main()
