# Jarvis-project
an AI assistant that observes a user's workspace, provides step-by-step guidance for hands-on tasks, and monitors progress to correct mistakes in real time. Starting with LEGO assembly, JARVIS aims to support a wide range of physical tasks through computer vision and multi-agent AI.

## Project structure

```
Python/
  server.py              Flask app
  jarvis_vision/         detection and step verification
  jarvis_main/           main model: LLM guidance, audio narration
  requirements.txt       base dependencies
  requirements-main.txt  extra dependencies for jarvis_main
frontend/                React app
```
