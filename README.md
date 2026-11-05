# Jarvis-project
an AI assistant that observes a user's workspace, provides step-by-step guidance for hands-on tasks, and monitors progress to correct mistakes in real time. Starting with LEGO assembly, JARVIS aims to support a wide range of physical tasks through computer vision and multi-agent AI.

## Run the app

```bash
cp .env.example .env                       # add GEMINI_API_KEY; the coach still works without it
cd Python && pip install -r requirements.txt && python server.py
cd frontend && npm install && npm run dev  # in a second terminal
```

The vision system decides whether a step is right. Gemini only words the advice, and if it is
unavailable a built-in message is used, marked `fallback` in the UI. For the microphone module:
`pip install -r requirements-audio.txt`, then `python -m jarvis_vision.audio_narration`.
