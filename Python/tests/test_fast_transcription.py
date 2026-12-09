import io
import json
import os
import unittest
from unittest import mock
from jarvis_audio import fast_transcription as asr


class FastTranscriptionTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"JARVIS_TRANSCRIPTION_PROVIDER":"openai",
            "OPENAI_API_KEY":"test-key"})
        self.env.start(); self.addCleanup(self.env.stop)
        asr._retry_after = 0
        self.addCleanup(setattr, asr, "_retry_after", 0)

    def test_audio_only_request_preserves_literal_text(self):
        with mock.patch.object(asr.urllib.request, "urlopen",
                return_value=io.BytesIO(json.dumps({"text":"Um, is this the piece?"}).encode())) as post:
            self.assertEqual(asr.try_transcribe(b"RIFF-recording"), "Um, is this the piece?")
        request = post.call_args.args[0]
        self.assertIn(b"RIFF-recording", request.data)
        self.assertNotIn(b'name="prompt"', request.data)
        self.assertEqual(post.call_args.kwargs["timeout"], 6)

    def test_valid_empty_transcript_does_not_trigger_another_service(self):
        with mock.patch.object(asr.urllib.request, "urlopen", return_value=io.BytesIO(b'{"text":""}')):
            self.assertEqual(asr.try_transcribe(b"wav"), "")

    def test_failure_falls_back_without_repeating_the_timeout_next_turn(self):
        with mock.patch.object(asr.urllib.request, "urlopen", side_effect=TimeoutError) as post:
            self.assertIsNone(asr.try_transcribe(b"wav"))
            self.assertIsNone(asr.try_transcribe(b"wav"))
            self.assertEqual(post.call_count, 1)

    def test_disabled_provider_never_calls_openai(self):
        with mock.patch.dict(os.environ, {"JARVIS_TRANSCRIPTION_PROVIDER":"gemini"}), mock.patch.object(asr.urllib.request, "urlopen") as post:
            self.assertIsNone(asr.try_transcribe(b"wav"))
            post.assert_not_called()
