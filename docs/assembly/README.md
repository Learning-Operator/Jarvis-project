# Assembly graph (`Python/jarvis_assembly/`)

The internal model for **static 3D builds**: LEGO, flat-pack or wooden furniture, CAD and mechanical
assemblies. A build is a graph:

```
PartDefinition   one kind of part: shape, size_mm, connectors, symmetry          (shared)
PartInstance     one physical part ("Left side panel"), pointing at a definition
Joint            edge: connector of part A mated to connector of part B (+ angle, gap, hardware)
AssemblyStep     which instances appear and which joints are made in this step
ground           the part that rests on the table
```

**Positions are never typed in.** The ground part sits on the table; every other part is placed by
snapping its connector onto a connector of a part already placed (`solve.py`). The same file always
gives the same geometry, and the code checks it:

| Problem | Meaning |
|---|---|
| `floating` | a part no joint made so far connects to the ground part |
| `loop_mismatch` | two joint paths put the same part in different places (e.g. a top on two sides of different heights) |
| `collision` | two parts overlap (directly joined parts are exempt: pegs, dowels and studs go into their partner) |
| `below_table` | part of the build is under z = 0 |
| `connector_reused` | one stud or hole used by two joints |
| `overhang` (warning) | in the finished build, a part rests on others but its centre is not above them (a roof hanging off the walls) |

Each problem is reported once, at the first step where it appears.

## Conventions

Millimetres, z up, +x right, +y away from the person. A part's origin is the centre of its bounding
box; `size_mm` is that box along the part's x, y, z (a cylinder's axis is its z). A connector is a
frame on the part whose z points **out** of the part. It is easiest to give it by face:

```json
{"name": "top_left", "type": "face", "face": "top", "offset_mm": [-191, 0, 0]}
{"name": "stud", "type": "stud", "face": "top", "pattern": {"count": [2, 4], "pitch_mm": [8, 8]}}
```

A joint puts B's connector on A's, facing each other, then turns B by `angle_deg` about that axis.
`tilt_deg` leans B over, pivoting on the joint (on a top-face connector, positive leans toward the
back, +y): a reclined back rest, a sloped roof panel. The reference text then says
"top faces up, tilted 20 degrees toward back".
Connector types say what may mate (stud/antistud, peg/hole, screw/threaded_hole, face/face, ...).
Small fasteners go in a joint's `hardware` instead of being parts, and still appear in the bill of
materials. `symmetry` (`auto` / `none` / `{"axis": "z", "fold": n}`) says which turns of a part
look the same, so a plain panel turned end for end is not a mistake.

See [`examples/assemblies/small_shelf.json`](../../Python/examples/assemblies/small_shelf.json).

## Graph state per step

`step_states(assembly)` gives one `StepState` per step: every part present with its world pose and
which way it faces, the joints made, what is new, where each new part sits relative to the part it
attaches to, the connectors the **next** step attaches to, the overall size, and any problems.
`to_dict()` is JSON; `to_prompt_text()` is the short reference the main model reads:

```
Reference model after step 2 of 5 (mm, z up, +x right, +y away from the person).
Overall size so far: 400 wide x 200 deep x 318 tall.
Parts in place (2):
- NEW Left side panel [left_side] centre (-191, 0, 168), top faces up, x side faces right; joined to Bottom panel [bottom] (bottom to top_left)
- Bottom panel [bottom] centre (0, 0, 9), top faces up, x side faces right; joined to Left side panel [left_side] (top_left to bottom)
In this step Left side panel [left_side] goes above and to the left of Bottom panel [bottom], top facing up, joined at (-191, 0, 18).
Joint made: bottom.top_left (face) to left_side.bottom (face) with 2 x 8 mm wood dowel, 2 x cam lock
Next step adds: Right side panel. Right side panel [right_side] attaches at Bottom panel [bottom] connector top_right (up-facing face).
```

## In the live loop

`to_task_instructions(assembly)` turns an assembly into the plan the loop already follows. Each step
keeps its text and gains `reference` (the state above). `jarvis_loop`'s step judge and the Gemini
advisor put it in their prompts, so a photo is judged against exact parts, positions and joints.
Plans without `reference` behave exactly as before.

```bash
cd Python
python -m jarvis_assembly check examples/assemblies/small_shelf.json            # problems + every step
python -m jarvis_assembly plan examples/assemblies/small_shelf.json > shelf_plan.json
python -m jarvis_loop.live --plan shelf_plan.json --gemini                       # follow it on camera
```

## From a typed request (needs a model)

```bash
python -m jarvis_assembly generate "build a small two-shelf bookcase" --out bookcase.json
```

Uses Gemini when `GEMINI_API_KEY` is set, otherwise the instruction model (`JARVIS_LLM_*`).
1. **Parts**: is this a static 3D assembly at all? If not, the answer is `fits: false` and the
   normal planner should be used. If so: every part definition and instance.
2. **Fit**: the joints of the finished build, the ground part and the steps.
   **LEGO** is the exception: the model gives each brick's stud-grid position (x, y, layer, rotation)
   and code adds the baseplate and derives every stud joint (`from_buildspec`). Asked to name stud
   connectors directly, Gemini picked wrong ones in three attempts out of three; grid positions are
   what it handles well, and what the existing LEGO designer already uses.

Each reply is parsed and solved; format errors, overlaps, floating parts, joints that cannot close and
overhangs are sent back to the model to fix (2 retries per stage by default; an answer with only
warnings is kept if no retry does better). Then the step states are computed. With
`gemini-3.6-flash` one assembly takes about 2 minutes (two calls of 40 to 80 s each).

## LEGO

`from_buildspec(build)` converts any `examples/builds` LEGO build: studs and anti-studs become
connectors (8 mm pitch, 3.2 mm plates) and a baseplate under the footprint is the ground part.
`python -m jarvis_assembly from-build examples/builds/stacked_bricks.json`.

## Checking real poses

`compare(assembly, step, observed)` takes `{instance_id: Pose}` from any pose estimator (point-cloud
registration, a CAD-based pose model) in any world frame, and compares **relative** poses across
each joint with the part's symmetry and the joint's tolerance. It answers `correct`, `in_progress`
(parts of this step not seen yet) or `incorrect`, with `missing_part`, `wrong_position`,
`wrong_orientation` or `extra_part` findings. Nothing produces those poses from the camera yet.

## HTTP

`/api/assembly/...` (registered in `server.py`, documented at the top of `jarvis_assembly/api.py`):
`status`, `generate`, `check`, `compare`, `examples`, `examples/<id>`. `generate` and `check`
return the assembly, bill of materials, report, states, and a `plan` that `POST /api/loop/sessions`
accepts as is.

## Limits

- Collision uses bounding boxes, so round parts are checked as boxes (stricter than reality).
- No physics: tipping, forces, friction, flexing are not modelled.
- Joints are rigid or revolute; parts that slide, bend, or are held only by friction are not modelled.
- A model writing connectors can still get them wrong in ways that solve cleanly; the solver only
  guarantees the result is consistent, not that it matches the real product.
