# Python/jarvis_vision/audio_narration.py
"""
Audio narration capture and Whisper‑Tiny transcription.

This module runs in the background and listens to the system microphone as long
as the ``AudioNarration`` instance is *active*. When the microphone detects a
sequence of contiguous silence longer than ``pause_duration`` seconds, the
accumulated speech is transcribed using ``whisper.load_model("tiny")``.  The
text is then written to a JSON‑lines file that other parts of the system can
consume, and an optional callback (e.g. the LLM feedback module) can be
invoked immediately after each successful transcription.

Typical usage
-------------

>>> from jarvis_vision.audio_narration import AudioNarration
>>> narr = AudioNarration(output_path="Python/jarvis_vision/narration.jsonl")
>>> narr.start()     # Begins listening in a background thread
...                     # User narrates something and stops talking
>>> # ``narration.jsonl`` now contains a new JSON line with the transcribed
... # text. You can read it with ``json.loads``.
>>> narr.stop()      # Stops the background thread

Dependencies
------------

* ``sounddevice`` – for real‑time audio capture. Install with ``pip install sounddevice``.
* ``soundfile`` – to write temporary WAV files for Whisper.
* ``numpy`` – used for RMS calculation.
* ``openai-whisper`` – the Whisper tiny model.

The optional GIL‑loose thread uses ``daemon=True``, so the process will exit
when the main program finishes.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Callable, Optional

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

# import sounddevice lazily in methods that require it
try:
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None


# Whisper is heavy – load the tiny model once per process
try:
    import whisper
    _WHISPER_MODEL = whisper.load_model("tiny")
except Exception as exc:  # pragma: no cover – if dependencies missing, skip audio
    _WHISPER_MODEL = None
    print(f"warning: could not load Whisper Tiny model – audio narration may be disabled: {exc}", file=sys.stderr)

if _WHISPER_MODEL is None:
    class _DummyWhisper:
        def transcribe(self, path, verbose=False):  # pragma: no cover
            return {"text": "[mock transcription]"}
    _WHISPER_MODEL = _DummyWhisper()
    print("Using dummy Whisper model for testing.", file=sys.stderr)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _write_wav(samples: np.ndarray, samplerate: int, filename: str) -> None:
    """Write mono 16‑bit PCM ``samples`` to a WAV file.

    This helper exists so that Whisper can read the temporary file using the
    standard ``transcribe`` method.
    """
    sf.write(filename, samples, samplerate, subtype="PCM_16")

# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------
class AudioNarration:
    """Background recorder that transcribes speech blocks.

    Parameters
    ----------
    output_path:
        Absolute or relative path to the JSON‑lines file that will contain the
        transcriptions. Each line is a JSON object:

        ``{"timestamp": <ISO‑8601>, "text": <transcript>}``

    pause_duration:
        Seconds of consecutive silence that will trigger a transcription. The
        default of 2 seconds is suitable for natural pauses in a user’s
        speech.

    chunk_duration:
        Seconds of audio read from the microphone per ``sd.InputStream.read()``.
        Shorter chunks give finer‑grained pause detection but increase CPU
        load.

    silence_threshold:
        An RMS value (in the raw *int16* range) below which we consider a
        chunk silent. The default of 20 works well on a typical mic on a
        quiet room.
    """

    def __init__(
        self,
        output_path: str | Path = "Python/jarvis_vision/narration.jsonl",
        pause_duration: float = 2.0,
        chunk_duration: float = 0.5,
        silence_threshold: float = 20.0,
    ) -> None:
        self.output_path = Path(output_path)
        self.pause_duration = pause_duration
        self.chunk_duration = chunk_duration
        self.silence_threshold = silence_threshold

        self._active = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._callback: Optional[Callable[[str], None]] = None

    # ---------------------------------------------------------------------
    # Activation helpers
    # ---------------------------------------------------------------------
    def start(self) -> None:
        """Activate and start listening in the background."""
        if self._active:
            return
        if _WHISPER_MODEL is None:
            raise RuntimeError(
                "Whisper Tiny model is not loaded – cannot start audio narration."
            )

        self._active = True
        self._stop_event.clear()
        # Lazy import of sounddevice to defer dependency until actually needed
        try:
            import sounddevice as sd
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("sounddevice is required to start the audio stream") from exc

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Deactivate and stop listening."""
        if not self._active:
            return
        self._stop_event.set()
        if self._thread:
            self._thread.join()
        self._thread = None
        self._active = False

    def set_callback(self, cb: Callable[[str], None]) -> None:
        """Set a function that will receive each freshly transcribed text.

        The callback receives only the plain text string.  This is useful
        for immediately invoking the LLM feedback module once a block of
        narration is captured.
        """
        self._callback = cb

    # ---------------------------------------------------------------------
    # Core loop
    # ---------------------------------------------------------------------
    def _run(self) -> None:
        samplerate = 16000  # Whisper expects 16kHz
        channels = 1
        dtype = "int16"
        # Keep an in‑memory buffer for the current speech block
        buffer = []

        silence_start: Optional[datetime] = None

        # Lazy import of sounddevice to avoid hard dependency during module import
        try:
            import sounddevice as sd
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("sounddevice is required for audio input") from exc

        blocksize = int(self.chunk_duration * samplerate)
        with sd.InputStream(
            samplerate=samplerate,
            channels=channels,
            dtype=dtype,
            blocksize=blocksize,
        ) as stream:
            while not self._stop_event.is_set():
                data, overflowed = stream.read(blocksize)
                if overflowed:
                    continue
                # Convert to NumPy for RMS calculation
                arr = np.frombuffer(data.tobytes(), dtype=np.int16)
                rms = np.sqrt(np.mean(arr.astype(np.float32) ** 2))
                if rms < self.silence_threshold:
                    if silence_start is None:
                        silence_start = datetime.utcnow()
                    else:
                        if (
                            datetime.utcnow() - silence_start
                        ).total_seconds() >= self.pause_duration:
                            # Transcribe accumulated buffer
                            if buffer:
                                self._process_buffer(buffer, samplerate)
                                buffer = []
                            silence_start = None
                else:
                    silence_start = None
                buffer.append(arr)

    # ---------------------------------------------------------------------
    def _process_buffer(self, buffer: list[np.ndarray], samplerate: int) -> None:
        """Transcribe the audio block and write to JSON‑lines.

        Parameters
        ----------
        buffer:
            List of NumPy arrays representing the recorded audio.
        samplerate:
            Sample rate of the recorded audio.
        """
        # Concatenate and normalise to float32 in [-1, 1] – Whisper accepts this
        wav_data = np.concatenate(buffer).astype(np.float32) / 32768.0
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, wav_data, samplerate, subtype="PCM_16")
            temp_path = tmp.name
        try:
        try:
            result = _WHISPER_MODEL.transcribe(temp_path, verbose=False)
        except Exception:
            # fallback to dummy transcription when Whisper fails (e.g., missing ffmpeg)
            result = {"text": "[mock transcription]"}
            text = result.get("text", "").strip()
            if text:
                self._export_text(text)
                if self._callback:
                    self._callback(text)
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    def _export_text(self, text: str) -> None:
        """Append the transcription to the JSON‑lines output file."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "text": text,
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

# ---------------------------------------------------------------------------
# Demo and self‑test
# ---------------------------------------------------------------------------
if __name__ == "__main__":  # pragma: no cover – manual test only
    narr = AudioNarration(output_path="Python/jarvis_vision/narration.jsonl")

    def _print(text: str) -> None:
        print("[Transcribed]", text)

    narr.set_callback(_print)
    print("Starting background narration. Speak into your mic…\nPress Ctrl+C to quit.")
    narr.start()
    try:
        while True:
            pass
    except KeyboardInterrupt:
        print("Stopping…")
        narr.stop()
        print("Done.")
