# Python/jarvis_vision/audio_narration.py
"""
Audio narration capture and Whisper-Tiny transcription.

``AudioNarration`` listens to the system microphone in the background while it is
*active*. Speech followed by ``pause_duration`` seconds of silence is transcribed
with Faster-Whisper (tiny). The text is appended to a JSON-lines file that other
parts of the system can read, and an optional callback (e.g. the live loop or the
LLM feedback module) is called with each transcription.

Typical usage
-------------

>>> from jarvis_vision.audio_narration import AudioNarration
>>> narr = AudioNarration(output_path="Python/jarvis_vision/narration.jsonl")
>>> narr.set_callback(print)
>>> narr.start()     # begins listening in a background thread
...                  # the user says something and stops talking
>>> narr.stop()      # stops listening

Only what follows actual speech is transcribed: silence on its own is never sent to
Whisper (it answers silence with made-up words such as "You"), and a failed
transcription produces nothing rather than placeholder text.

Dependencies
------------

* ``numpy``
* ``sounddevice`` - microphone capture (only needed by ``start``)
* ``faster-whisper`` - the Whisper tiny model (loaded on first use, not on import)

Importing this module needs numpy only, so the rest of the system and the tests
work on machines without a microphone or the model.
"""

from __future__ import annotations

import json
import math
import queue
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, List, Optional

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

SAMPLERATE = 16000  # Whisper expects 16 kHz mono


class _LazyWhisper:
    """Faster-Whisper, loaded once per process and only when first needed."""

    def __init__(self, size: str = "tiny", language: Optional[str] = "en") -> None:
        self.size = size
        self.language = language
        self._model: Any = None
        self._lock = threading.Lock()

    def load(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    from faster_whisper import WhisperModel
                except Exception as exc:
                    raise RuntimeError(f"faster-whisper is required for transcription: {exc}") from exc
                self._model = WhisperModel(self.size, device="cpu", compute_type="int8")
            return self._model

    def transcribe(self, audio: Any) -> Any:
        """``audio``: float32 samples at 16 kHz (or a file path). Returns (segments, info)."""
        return self.load().transcribe(audio, language=self.language, vad_filter=True,
                                      condition_on_previous_text=False)


_WHISPER_MODEL = _LazyWhisper()


def _text_of(result: Any) -> str:
    """Text from a transcription result: Faster-Whisper's (segments, info), a dict, or a string."""
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        return str(result.get("text", "")).strip()
    segments, _info = result
    return "".join(seg.text for seg in segments).strip()


def decode_recording(source: Any) -> Any:
    """A recording (file path or open binary file: wav, webm, mp3...) as float32 samples at 16 kHz mono.

    Done here with PyAV (installed with faster-whisper) rather than by Faster-Whisper itself, whose
    own file loader passes an argument that recent PyAV versions reject.
    """
    try:
        import av
    except Exception as exc:
        raise RuntimeError(f"PyAV (installed with faster-whisper) is required to read recordings: {exc}") from exc
    chunks = []
    try:
        with av.open(source, mode="r") as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise ValueError("the recording has no audio track")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLERATE)
            for frame in container.decode(stream):
                chunks += [out.to_ndarray().reshape(-1) for out in resampler.resample(frame)]
            try:
                chunks += [out.to_ndarray().reshape(-1) for out in resampler.resample(None)]  # what is buffered
            except Exception:
                pass
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"could not read the recording: {exc}") from exc
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def transcribe_audio(source: Any) -> str:
    """Transcribe one recording: a file path, an open binary file (wav, webm, mp3...) or float32
    samples at 16 kHz. Returns "" if there is no speech in it. Raises RuntimeError if the
    Whisper model is not available or the recording cannot be read."""
    audio = source if np is not None and isinstance(source, np.ndarray) else decode_recording(source)
    if audio.size == 0:
        return ""
    try:
        return _text_of(_WHISPER_MODEL.transcribe(audio))
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"could not transcribe the recording: {exc}") from exc


class AudioNarration:
    """Background recorder that transcribes blocks of speech.

    Parameters
    ----------
    output_path:
        JSON-lines file the transcriptions are appended to, one object per line:
        ``{"timestamp": <ISO-8601>, "text": <transcript>}``. ``None`` writes no file.

    pause_duration:
        Seconds of silence after speech that end a block and trigger transcription.

    chunk_duration:
        Seconds of audio read from the microphone at a time. Shorter chunks give
        finer pause detection but more CPU load.

    silence_threshold:
        RMS (in the raw int16 range) below which a chunk counts as silent. The
        default of 20 suits a typical microphone in a quiet room; raise it in a
        noisy one.

    max_duration:
        A block is transcribed after this many seconds even without a pause, so
        constant background noise cannot grow the buffer forever.
    """

    def __init__(
        self,
        output_path: str | Path | None = "Python/jarvis_vision/narration.jsonl",
        pause_duration: float = 2.0,
        chunk_duration: float = 0.5,
        silence_threshold: float = 20.0,
        max_duration: float = 30.0,
    ) -> None:
        if chunk_duration <= 0 or pause_duration <= 0:
            raise ValueError("chunk_duration and pause_duration must be positive")
        self.output_path = Path(output_path) if output_path else None
        self.pause_duration = pause_duration
        self.chunk_duration = chunk_duration
        self.silence_threshold = silence_threshold
        self.max_duration = max_duration
        self.error: Optional[Exception] = None  # why listening stopped by itself, if it did

        self._active = False
        self._threads: List[threading.Thread] = []
        self._stop_event = threading.Event()
        self._callback: Optional[Callable[[str], None]] = None
        self._blocks: "queue.Queue[Any]" = queue.Queue()
        self._reset()

    # ---------------------------------------------------------------------
    # Activation helpers
    # ---------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> None:
        """Start listening in the background. Raises RuntimeError if the microphone
        library or the Whisper model is not available."""
        if self._active:
            return
        if np is None:
            raise RuntimeError("numpy is required for audio narration")
        try:
            import sounddevice  # noqa: F401  (checked here so a missing library fails at start, not in the thread)
        except Exception as exc:
            raise RuntimeError(f"sounddevice is required to start the audio stream: {exc}") from exc
        if hasattr(_WHISPER_MODEL, "load"):
            _WHISPER_MODEL.load()

        self.error = None
        self._stop_event.clear()
        self._reset()
        self._active = True
        self._threads = [threading.Thread(target=self._run, daemon=True),
                         threading.Thread(target=self._transcribe_blocks, daemon=True)]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """Stop listening. Speech already captured is still transcribed first."""
        if not self._active and not self._threads:
            return
        self._stop_event.set()
        for thread in self._threads:
            thread.join()
        self._threads = []
        self._active = False

    def set_callback(self, cb: Callable[[str], None]) -> None:
        """Set a function that receives each freshly transcribed text (a plain string).

        It is called on a background thread; hand the text to a queue rather than
        touching objects owned by another thread.
        """
        self._callback = cb

    # ---------------------------------------------------------------------
    # Core loop
    # ---------------------------------------------------------------------
    def _reset(self) -> None:
        self._buffer: List[Any] = []
        self._lead_in: Any = None   # the last silent chunk before speech, so the first word is not clipped
        self._silent_chunks = 0
        self._heard_speech = False

    def _feed(self, chunk: Any) -> Any:
        """Add one microphone chunk (int16 samples). Returns a finished block of speech
        (one int16 array) when a pause or ``max_duration`` ends it, otherwise ``None``."""
        rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2))) if chunk.size else 0.0
        if rms >= self.silence_threshold:
            if not self._heard_speech and self._lead_in is not None:
                self._buffer.append(self._lead_in)
            self._heard_speech = True
            self._silent_chunks = 0
            self._buffer.append(chunk)
        elif self._heard_speech:
            self._silent_chunks += 1
            self._buffer.append(chunk)
        else:
            self._lead_in = chunk
            return None

        pause_chunks = max(1, math.ceil(self.pause_duration / self.chunk_duration))
        max_chunks = max(1, math.ceil(self.max_duration / self.chunk_duration))
        if self._silent_chunks >= pause_chunks or len(self._buffer) >= max_chunks:
            block = np.concatenate(self._buffer)
            self._reset()
            return block
        return None

    def _run(self) -> None:
        """Read the microphone and queue each finished block of speech for transcription."""
        blocksize = int(self.chunk_duration * SAMPLERATE)
        try:
            import sounddevice as sd

            with sd.InputStream(samplerate=SAMPLERATE, channels=1, dtype="int16", blocksize=blocksize) as stream:
                while not self._stop_event.is_set():
                    data, _overflowed = stream.read(blocksize)
                    block = self._feed(np.asarray(data, dtype=np.int16).reshape(-1))
                    if block is not None:
                        self._blocks.put(block)
            if self._heard_speech and self._buffer:  # stopped mid-sentence: keep what was said
                self._blocks.put(np.concatenate(self._buffer))
        except Exception as exc:
            self.error = exc
            self._active = False
            print(f"warning: audio narration stopped: {exc}", file=sys.stderr)
        finally:
            self._blocks.put(None)  # tells the transcriber there is nothing more to come

    def _transcribe_blocks(self) -> None:
        """Transcribe queued blocks on their own thread, so the microphone keeps being read meanwhile."""
        while True:
            block = self._blocks.get()
            if block is None:
                return
            self._process_buffer([block], SAMPLERATE)

    # ---------------------------------------------------------------------
    def _process_buffer(self, buffer: list, samplerate: int) -> None:
        """Transcribe one block of audio, write it to the JSON-lines file and call the callback.

        Parameters
        ----------
        buffer:
            List of int16 NumPy arrays holding the recorded audio.
        samplerate:
            Sample rate of the recording; Whisper needs 16 kHz.
        """
        if samplerate != SAMPLERATE:
            raise ValueError(f"audio must be {SAMPLERATE} Hz, got {samplerate}")
        audio = np.concatenate(buffer).astype(np.float32) / 32768.0
        try:
            text = _text_of(_WHISPER_MODEL.transcribe(audio))
        except Exception as exc:
            print(f"warning: Whisper failed: {exc}", file=sys.stderr)
            return
        if not text:
            return
        try:
            self._export_text(text)
        except OSError as exc:
            print(f"warning: could not write the narration file: {exc}", file=sys.stderr)
        if self._callback:
            try:
                self._callback(text)
            except Exception as exc:  # a failing listener must not stop the microphone
                print(f"warning: narration callback failed: {exc!r}", file=sys.stderr)

    def _export_text(self, text: str) -> None:
        """Append the transcription to the JSON-lines output file."""
        if self.output_path is None:
            return
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "text": text,
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# Demo and self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":  # pragma: no cover - manual test only
    import time

    narr = AudioNarration(output_path="Python/jarvis_vision/narration.jsonl")
    narr.set_callback(lambda text: print("[Transcribed]", text))
    print("Loading the model and starting the microphone...")
    try:
        narr.start()
    except RuntimeError as exc:
        raise SystemExit(f"Could not start: {exc}")
    print("Speak into your mic. Press Ctrl+C to quit.")
    try:
        while narr.active:
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("Stopping...")
    narr.stop()
    print("Done.")
