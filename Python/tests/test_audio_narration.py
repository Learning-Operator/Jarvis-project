import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from jarvis_vision.audio_narration import AudioNarration, SpeechSegmenter
except ImportError:  # numpy not installed
    np = None


def chunk(level):
    return np.full(100, level, dtype=np.int16)


@unittest.skipIf(np is None, "numpy not installed")
class SegmenterTests(unittest.TestCase):
    def setUp(self):
        self.seg = SpeechSegmenter(chunk_duration=0.5, pause_duration=1.0,
                                   silence_threshold=100, max_block_duration=3.0)

    def test_silence_alone_never_produces_a_block(self):
        for _ in range(50):
            self.assertIsNone(self.seg.feed(chunk(0)))
        self.assertIsNone(self.seg.flush())

    def test_pause_ends_a_block(self):
        self.assertIsNone(self.seg.feed(chunk(1000)))
        self.assertIsNone(self.seg.feed(chunk(0)))
        block = self.seg.feed(chunk(0))
        self.assertEqual(len(block), 300)
        self.assertEqual(block.dtype, np.float32)
        self.assertLess(abs(block).max(), 1.0)

    def test_short_gap_does_not_split_speech(self):
        self.seg.feed(chunk(1000))
        self.seg.feed(chunk(0))
        self.assertIsNone(self.seg.feed(chunk(1000)))
        self.assertIsNone(self.seg.feed(chunk(0)))

    def test_endless_noise_is_capped(self):
        results = [self.seg.feed(chunk(1000)) for _ in range(6)]
        self.assertIsNotNone(results[5])
        self.assertTrue(all(r is None for r in results[:5]))

    def test_flush_returns_unfinished_speech(self):
        self.seg.feed(chunk(1000))
        self.assertEqual(len(self.seg.flush()), 100)
        self.assertIsNone(self.seg.flush())


@unittest.skipIf(np is None, "numpy not installed")
class TranscribeTests(unittest.TestCase):
    def test_block_is_saved_and_a_bad_callback_does_not_end_the_loop(self):
        class FakeModel:
            def transcribe(self, audio, **kwargs):
                return {"text": " hello "}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "narration.jsonl"
            narr = AudioNarration(output_path=path)
            narr._model = FakeModel()
            seen = []

            def callback(text):
                seen.append(text)
                raise RuntimeError("boom")

            narr.set_callback(callback)
            narr._blocks.put(np.zeros(10, dtype=np.float32))
            narr._blocks.put(np.zeros(10, dtype=np.float32))
            narr._blocks.put(None)
            narr._transcribe_loop()

            self.assertEqual(seen, ["hello", "hello"])
            lines = path.read_text().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["text"], "hello")


if __name__ == "__main__":
    unittest.main()
