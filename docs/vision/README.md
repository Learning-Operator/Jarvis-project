# Vision module quickstart

Lives in `Python/jarvis_vision/`. Run everything from the `Python/` folder.

```bash
cd Python
python3 -m unittest discover -s tests -v          # API tests need flask (in requirements.txt)
python3 -m jarvis_vision.eval examples/eval/cases.jsonl
```

Optional: `pip install jsonschema` to also validate outputs against `schemas/` in the tests.

Check what is in front of you against a build step from the command line (no code needed):

```bash
# LEGO
python3 -m jarvis_vision.check examples/builds/tiny_tower.json examples/pieces/step2_wrong_color.json --step 2
# A non-LEGO task (toy breadboard circuit), same tool, same core
python3 -m jarvis_vision.check examples/builds/led_circuit.json examples/items/led_step2_wrong_value.json --step 2
```

Turn an LDraw model (.ldr or .mpd) into a build spec, then check against it:

```bash
python3 -m jarvis_vision.ldraw examples/ldraw/tiny_tower.ldr --id tiny --out /tmp/tiny.json
python3 -m jarvis_vision.check /tmp/tiny.json examples/pieces/step2_correct.json --step 2
```

Use `--ignore 3811` (repeatable) to leave out a part such as a baseplate. Unsupported parts (anything
not in the part table, tilted or flipped parts) stop the conversion with the line number instead of
guessing. `layer` is height in plate units (a brick is 3).

The items file is a list of entities: `kind`, `attributes`, `location`, optional `orientation` and
`confidence`. For LEGO, the older shorthand (`piece_type`, `color`, `x`, `y`, `layer`, `rotation`) still
works. Add `--hand` to simulate a hand in the frame.

Minimal use in code:

```python
import json
from jarvis_vision import BuildSpec, SceneState, lego_piece, verify

build = BuildSpec.from_dict(json.load(open("examples/builds/tiny_tower.json")))
scene = SceneState(timestamp=0, entities=[
    lego_piece("brick_2x4", "red", 0, 0, 0, 0),
    lego_piece("brick_2x4", "green", 0, 0, 1, 90),   # should be blue
])
result = verify(scene, build, step=2)
print(result.status, [(e.error_type.value, e.detail) for e in result.errors])
```

HTTP (optional): add to `Python/server.py`

```python
from jarvis_vision.api import vision_bp
app.register_blueprint(vision_bp)
```

then `POST /api/vision/verify` with `{"build_id": "tiny_tower", "step": 2, "scene": {...}}`.

To add a new kind of task, add a `Domain` in `jarvis_vision/domains.py` (what "same place" and "same
orientation" mean) and a way to produce a `BuildSpec` and scenes for it. The verifier does not change.
To plug in a real detector, implement `Detector.detect(frame, timestamp) -> SceneState`
(see `jarvis_vision/detectors/base.py`) and pass it to `MonitorPipeline`.
Design rationale and roadmap: [DESIGN.md](DESIGN.md).
