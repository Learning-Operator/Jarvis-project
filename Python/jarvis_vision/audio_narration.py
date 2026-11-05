"""Microphone narration: capture speech in the background and transcribe it with Whisper.

Each block of speech, ended by a pause, is transcribed, appended to a JSON-lines file
as {"timestamp", "text"}, and passed to an optional callback such as the guidance module.

    narr = AudioNarration(output_path="narration.jsonl")
    narr.set_callback(print)
    narr.start()
    ...
    narr.stop()

Needs requirements-audio.txt. Those imports happen on start(), so importing this module
is cheap and does not need a microphone, PortAudio or a model download.
"""
from __future__ import annotations

import json
import queue
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, List, Optional

import numpy as np

SAMPLE_RATE = 16000  # what Whisper expects

_model: Any = None
_model_lock = threading.Lock()


def _load_model() -> Any:
    """Load the Whisper tiny model once per process, on first use."""
    global _model
    with _model_lock:
        if _model is None:
            import whisper

            _model = whisper.load_model("tiny")
        return _model


class SpeechSegmenter:
    """Groups int16 audio chunks into speech blocks. Knows nothing about microphones.

    Leading silence is dropped, so a quiet room never produces a block. That matters
    because Whisper tends to invent words when given silence.
    """

    def __init__(self, chunk_duration: float, pause_duration: float,
                 silence_threshold: float, max_block_duration: float) -> None:
        self.silence_threshold = silence_threshold
        self._pause_chunks = max(1, round(pause_duration / chunk_duration))
        self._max_chunks = max(1, round(max_block_duration / chunk_duration))
        self._chunks: List[np.ndarray] = []
        self._silent_run = 0

    def feed(self, chunk: np.ndarray) -> Optional[np.ndarray]:
        """Add a chunk. Returns a finished block as float32 in [-1, 1], or None."""
        rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
        if rms < self.silence_threshold:
            if not self._chunks:
                return None
            self._silent_run += 1
        else:
            self._silent_run = 0
        self._chunks.append(chunk)
        if self._silent_run >= self._pause_chunks or len(self._chunks) >= self._max_chunks:
            return self.flush()
        return None

    def flush(self) -> Optional[np.ndarray]:
        """Return whatever speech is buffered and reset."""
        if not self._chunks:
            return None
        block = np.concatenate(self._chunks).astype(np.float32) / 32768.0
        self._chunks = []
        self._silent_run = 0
        return block


class AudioNarration:
    """Background recorder that transcribes speech blocks.

    Capture and transcription run on separate threads, so the microphone keeps being
    read while Whisper is busy.

    silence_threshold is an RMS in the int16 range. Mics differ a lot: if blocks only
    end at max_block_duration, raise it; if speech gets cut off, lower it.
    """

    def __init__(self, output_path: str | Path = "narration.jsonl", pause_duration: float = 1.5,
                 chunk_duration: float = 0.25, silence_threshold: float = 300.0,
                 max_block_duration: float = 30.0, language: Optional[str] = "en") -> None:
        self.output_path = Path(output_path)
        self.chunk_duration = chunk_duration
        self.language = language
        self._segmenter = SpeechSegmenter(chunk_duration, pause_duration,
                                          silence_threshold, max_block_duration)
        self._stop_event = threading.Event()
        self._blocks: "queue.Queue[Optional[np.ndarray]]" = queue.Queue()
        self._threads: List[threading.Thread] = []
        self._callback: Optional[Callable[[str], None]] = None
        self._model: Any = None

    def set_callback(self, cb: Callable[[str], None]) -> None:
        """Set a function that receives each freshly transcribed text."""
        self._callback = cb

    def start(self) -> None:
        """Start listening in the background. Raises if audio dependencies are missing."""
        if self._threads:
            return
        import sounddevice

        self._model = _load_model()
        self._stop_event.clear()
        self._threads = [
            threading.Thread(target=self._capture, args=(sounddevice,), daemon=True),
            threading.Thread(target=self._transcribe_loop, daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        """Stop listening, transcribing any speech still in progress first."""
        if not self._threads:
            return
        self._stop_event.set()
        for t in self._threads:
            t.join()
        self._threads = []

    def _capture(self, sd: Any) -> None:
        blocksize = int(self.chunk_duration * SAMPLE_RATE)
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                blocksize=blocksize) as stream:
                while not self._stop_event.is_set():
                    # An overflow means earlier samples were lost; this data is still good.
                    data, _overflowed = stream.read(blocksize)
                    block = self._segmenter.feed(data.flatten())
                    if block is not None:
                        self._blocks.put(block)
        except Exception as exc:
            print(f"warning: microphone capture stopped: {exc}", file=sys.stderr)
        finally:
            tail = self._segmenter.flush()
            if tail is not None:
                self._blocks.put(tail)
            self._blocks.put(None)  # tells the transcriber to finish

    def _transcribe_loop(self) -> None:
        while True:
            block = self._blocks.get()
            if block is None:
                return
            try:
                self._handle_block(block)
            except Exception as exc:  # one bad block must not end the session
                print(f"warning: narration block failed: {exc}", file=sys.stderr)

    def _handle_block(self, block: np.ndarray) -> None:
        # Passing an array rather than a file means Whisper does not need ffmpeg.
        result = self._model.transcribe(block, language=self.language, verbose=False)
        text = result.get("text", "").strip()
        if not text:
            return
        self._export_text(text)
        if self._callback:
            self._callback(text)

    def _export_text(self, text: str) -> None:
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "text": text}
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":  # manual test only
    narr = AudioNarration()
    narr.set_callback(lambda text: print("[Transcribed]", text))
    print("Loading Whisper...")
    narr.start()
    print("Speak into your mic. Press Enter to quit.")
    input()
    narr.stop()
