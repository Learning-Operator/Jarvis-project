# Vision module quickstart

Lives in `Python/jarvis_vision/`. Run everything from the `Python/` folder.

```bash
cd Python
python3 -m unittest discover -s tests -v          # 15 tests (API tests need flask, already in requirements.txt)
python3 -m jarvis_vision.eval examples/eval/cases.jsonl
```

Optional: `pip install jsonschema` to also validate outputs against `schemas/` in the tests.

Minimal use:

```python
import json
from jarvis_vision import BuildSpec, SceneState, verify

build = BuildSpec.from_dict(json.load(open("examples/builds/tiny_tower.json")))
scene = SceneState.from_dict({"timestamp": 0, "hand_present": False, "pieces": [...]})
result = verify(scene, build, step=2)
print(result.status, [e.error_type for e in result.errors])
```

HTTP (optional): add to `Python/server.py`

```python
from jarvis_vision.api import vision_bp
app.register_blueprint(vision_bp)
```

then `POST /api/vision/verify` with `{"build_id": "tiny_tower", "step": 2, "scene": {...}}`.

To plug in a real detector, implement `Detector.detect(frame, timestamp) -> SceneState`
(see `jarvis_vision/detectors/base.py`) and pass it to `MonitorPipeline`.
Design rationale and roadmap: [DESIGN.md](DESIGN.md).
