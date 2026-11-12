# test_audio_narration.py
# Needs numpy only: no microphone, sounddevice or Whisper model.

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import numpy as np

    from jarvis_vision import audio_narration
    from jarvis_vision.audio_narration import AudioNarration, _WHISPER_MODEL
except ImportError:  # pragma: no cover
    np = None

CHUNK = 8000  # 0.5 s at 16 kHz


def speech(n=1):
    rng = np.random.default_rng(0)
    return [rng.integers(-5000, 5000, CHUNK, dtype=np.int16) for _ in range(n)]


def silence(n=1):
    return [np.zeros(CHUNK, dtype=np.int16) for _ in range(n)]


@unittest.skipIf(np is None, "numpy not available")
class AudioNarrationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "narration.jsonl"

    def feed(self, narr, chunks):
        return [b for b in (narr._feed(c) for c in chunks) if b is not None]

    def test_import_does_not_load_the_model(self):
        self.assertIsNone(_WHISPER_MODEL._model)

    def test_export_text(self):
        """_export_text should write a JSON-line with timestamp and text."""
        narr = AudioNarration(output_path=str(self.path))
        narr._export_text("hello world")
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        entry = json.loads(lines[0])
        self.assertEqual(entry["text"], "hello world")
        self.assertTrue(entry["timestamp"].endswith("Z"))

    def test_no_output_path_writes_no_file(self):
        AudioNarration(output_path=None)._export_text("hello")
        self.assertFalse(self.path.exists())

    def test_process_buffer_calls_whisper_and_callback(self):
        mock_transcribe = MagicMock(return_value={"text": "test transcription"})
        with patch.object(_WHISPER_MODEL, "transcribe", mock_transcribe):
            narr = AudioNarration(output_path=str(self.path))
            collected = []
            narr.set_callback(collected.append)
            narr._process_buffer([np.zeros(1600, dtype=np.int16) for _ in range(3)], samplerate=16000)
        self.assertEqual(mock_transcribe.call_count, 1)
        audio = mock_transcribe.call_args[0][0]
        self.assertEqual((audio.dtype, audio.shape), (np.float32, (4800,)))
        self.assertEqual(collected, ["test transcription"])
        self.assertIn("test transcription", self.path.read_text())

    def test_faster_whisper_segments_are_joined(self):
        segments = [MagicMock(text=" Is this"), MagicMock(text=" right?")]
        with patch.object(_WHISPER_MODEL, "transcribe", return_value=(iter(segments), None)):
            narr = AudioNarration(output_path=None)
            collected = []
            narr.set_callback(collected.append)
            narr._process_buffer(speech(), 16000)
        self.assertEqual(collected, ["Is this right?"])

    def test_whisper_failure_says_nothing(self):
        with patch.object(_WHISPER_MODEL, "transcribe", side_effect=RuntimeError("boom")), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            narr = AudioNarration(output_path=str(self.path))
            collected = []
            narr.set_callback(collected.append)
            narr._process_buffer(speech(), 16000)
        self.assertEqual(collected, [])            # no placeholder text pretending to be the user
        self.assertFalse(self.path.exists())
        self.assertIn("Whisper failed", err.getvalue())

    def test_empty_transcription_and_failing_callback(self):
        narr = AudioNarration(output_path=None)
        collected = []
        narr.set_callback(collected.append)
        with patch.object(_WHISPER_MODEL, "transcribe", return_value={"text": "   "}):
            narr._process_buffer(speech(), 16000)
        self.assertEqual(collected, [])
        narr.set_callback(lambda text: 1 / 0)
        with patch.object(_WHISPER_MODEL, "transcribe", return_value="hi"), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            narr._process_buffer(speech(), 16000)
        self.assertIn("callback failed", err.getvalue())

    def test_pause_after_speech_ends_one_block(self):
        narr = AudioNarration(output_path=None, pause_duration=1.0, chunk_duration=0.5)
        blocks = self.feed(narr, silence(1) + speech(2) + silence(2))
        self.assertEqual(len(blocks), 1)
        self.assertEqual(len(blocks[0]), 5 * CHUNK)   # one chunk of lead-in, the speech, the pause

    def test_silence_alone_is_never_transcribed(self):
        narr = AudioNarration(output_path=None, pause_duration=1.0, chunk_duration=0.5)
        self.assertEqual(self.feed(narr, silence(40)), [])
        # ...including the silence that follows a finished block
        self.assertEqual(len(self.feed(narr, speech(1) + silence(2))), 1)
        self.assertEqual(self.feed(narr, silence(40)), [])

    def test_a_short_gap_does_not_split_a_sentence(self):
        narr = AudioNarration(output_path=None, pause_duration=1.0, chunk_duration=0.5)
        blocks = self.feed(narr, speech(1) + silence(1) + speech(1) + silence(2))
        self.assertEqual(len(blocks), 1)

    def test_constant_noise_is_cut_at_max_duration(self):
        narr = AudioNarration(output_path=None, chunk_duration=0.5, max_duration=2.0)
        blocks = self.feed(narr, speech(9))
        self.assertEqual([len(b) for b in blocks], [4 * CHUNK, 4 * CHUNK])

    def test_a_recording_file_is_decoded_and_transcribed(self):
        import wave
        try:
            import av  # noqa: F401
        except ImportError:
            self.skipTest("PyAV not installed")
        path = self.path.with_suffix(".wav")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(8000)                       # not 16 kHz mono: must be converted
            w.writeframes(np.repeat(speech()[0][:4000], 2).tobytes())
        heard = []

        def fake(audio):
            heard.append(audio)
            return "hello there"

        with patch.object(_WHISPER_MODEL, "transcribe", fake):
            with open(path, "rb") as f:
                self.assertEqual(audio_narration.transcribe_audio(f), "hello there")
            self.assertEqual(audio_narration.transcribe_audio(np.zeros(0, np.float32)), "")   # nothing recorded
        self.assertEqual(heard[0].dtype, np.float32)
        self.assertAlmostEqual(len(heard[0]) / 16000, 0.5, delta=0.05)
        self.assertEqual(len(heard), 1)
        with self.assertRaises(RuntimeError):
            audio_narration.transcribe_audio(io.BytesIO(b"not audio"))

    def test_start_without_sounddevice_is_a_clear_error_and_leaves_it_inactive(self):
        narr = AudioNarration(output_path=None)
        with patch.dict(sys.modules, {"sounddevice": None}):
            with self.assertRaises(RuntimeError) as ctx:
                narr.start()
        self.assertIn("sounddevice", str(ctx.exception))
        self.assertFalse(narr.active)
        narr.stop()  # harmless when never started

    def test_listens_to_a_microphone_stream_end_to_end(self):
        chunks = iter(silence(1) + speech(2) + silence(3))

        class FakeStream:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, n):
                try:
                    return next(chunks).reshape(-1, 1), False
                except StopIteration:
                    raise RuntimeError("microphone unplugged")

        fake_sd = MagicMock()
        fake_sd.InputStream.return_value = FakeStream()
        narr = AudioNarration(output_path=None, pause_duration=1.0, chunk_duration=0.5)
        collected = []
        narr.set_callback(collected.append)
        with patch.dict(sys.modules, {"sounddevice": fake_sd}), \
                patch.object(audio_narration, "_WHISPER_MODEL", MagicMock(transcribe=lambda audio: "is this right?")), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            narr.start()
            for thread in list(narr._threads):
                thread.join(timeout=5)
            narr.stop()
        self.assertEqual(collected, ["is this right?"])
        self.assertFalse(narr.active)
        self.assertIn("microphone unplugged", str(narr.error))
        self.assertIn("audio narration stopped", err.getvalue())
        self.assertEqual(fake_sd.InputStream.call_args.kwargs["samplerate"], 16000)


if __name__ == "__main__":
    unittest.main()
