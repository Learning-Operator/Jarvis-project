"""Resident Kokoro speech tuned for calm, conversational task guidance."""
import io
import os
import threading
from functools import lru_cache

_lock = threading.Lock()
_pipeline = None
_voice = None
VOICE = os.environ.get("JARVIS_TTS_VOICE", "af_heart")
SPEED = float(os.environ.get("JARVIS_TTS_SPEED", "1.0"))


def warm_up():
    global _pipeline, _voice
    with _lock:
        if _pipeline is None:
            import torch
            from kokoro import KPipeline
            torch.set_num_threads(2)
            pipeline = KPipeline(lang_code=VOICE[0], repo_id="hexgrad/Kokoro-82M", device="cpu")
            voice = pipeline.load_voice(VOICE)
            if VOICE == "af_heart":
                # A mostly Heart voice with a little Bella for a softer timbre.
                # Keep normal pacing so reassurance does not become sluggish.
                voice = voice * 0.8 + pipeline.load_voice("af_bella") * 0.2
            _voice, _pipeline = voice, pipeline
    return _pipeline


@lru_cache(maxsize=64)
def synthesize(text: str) -> bytes:
    import numpy as np
    import soundfile as sf
    pipeline = warm_up()
    with _lock:
        chunks = [audio.numpy() if hasattr(audio, "numpy") else audio
                  for _, _, audio in pipeline(text, voice=_voice, speed=SPEED, split_pattern=r"\n+")]
    if not chunks:
        raise ValueError("No spoken text was produced.")
    output = io.BytesIO()
    audio = np.concatenate([np.concatenate((chunk, np.zeros(1800, dtype=np.float32))) for chunk in chunks])
    fade = min(240, len(audio) // 2)
    if fade:
        audio[:fade] *= np.linspace(0, 1, fade)
        audio[-fade:] *= np.linspace(1, 0, fade)
    audio *= 0.92
    sf.write(output, audio, 24000, format="WAV", subtype="PCM_16")
    return output.getvalue()
