"""Audio-only ASR for live turns; no project text or camera hints contaminate recognition."""
import json
import os
import ssl
import time
import urllib.error
import urllib.request
import uuid
import certifi

_retry_after = 0.0


def try_transcribe(data):
    """Return text (including valid silence), or None to use the configured Gemini fallback."""
    global _retry_after
    if os.environ.get("JARVIS_TRANSCRIPTION_PROVIDER", "gemini").lower() != "openai":
        return None
    key = os.environ.get("OPENAI_API_KEY")
    if not key or time.monotonic() < _retry_after:
        return None
    boundary = "jarvis-" + uuid.uuid4().hex
    fields = {"model": os.environ.get("JARVIS_TRANSCRIPTION_MODEL", "gpt-4o-mini-transcribe"),
              "response_format": "json"}
    language = os.environ.get("JARVIS_TRANSCRIPTION_LANGUAGE", "en").strip()
    if language: fields["language"] = language
    parts = []
    for name, value in fields.items():
        parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n').encode())
    parts += [(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode(),
              data, f"\r\n--{boundary}--\r\n".encode()]
    # The service receives only the recording, never the build plan or previous assistant guesses.
    request = urllib.request.Request("https://api.openai.com/v1/audio/transcriptions",
        data=b"".join(parts), headers={"Authorization": "Bearer " + key,
            "Content-Type": "multipart/form-data; boundary=" + boundary}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=6,
                context=ssl.create_default_context(cafile=certifi.where())) as response:
            payload = json.loads(response.read())
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            raise ValueError("Missing transcript")
        return payload["text"].strip()[:2000]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        # Avoid spending another timeout on each utterance during an outage/auth failure.
        _retry_after = time.monotonic() + 60
        return None
