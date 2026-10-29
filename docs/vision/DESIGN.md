# JARVIS Vision: Design (v0.1, proposal)

Scope: **computer vision and scene understanding**, and **live monitoring, evaluation and correction**.
Everything here is a proposal for the team to challenge. The code in `jarvis_vision/` implements the
parts that don't need cameras or models yet, so the interfaces can be agreed on and tested early.

## 1. Direction (the decisions)

1. **Contract first.** The vision module talks to the rest of JARVIS through three JSON documents
   (`schemas/`): `BuildSpec` (ground truth, per build), `SceneState` (what the camera sees) and
   `VerificationResult` (what we tell the guidance agent). Agreeing on these unblocks every teammate
   before any model exists.
2. **Perception and verification are separate.** Detectors turn pixels into a `SceneState`.
   The verifier then *diffs* that structure against the `BuildSpec`. It is not a vision model's
   opinion of "does this look right". Reasons: mistakes become typed and explainable, it is cheap
   enough to run every frame, it is unit-testable without images, and it cannot hallucinate "looks fine".
3. **Detectors are swappable behind one interface** (`Detector.detect(frame) -> SceneState`).
   Start with whatever gets an end-to-end loop working (a VLM API or classical color/blob detection),
   collect data, then train a fast local detector. A likely end state is hybrid: local detector for
   continuous monitoring, VLM only for ambiguous frames.
4. **Four statuses, not two.** `correct`, `in_progress`, `incorrect`, `uncertain`.
   `in_progress` matters: while a user is still building a step, missing pieces are expected and must
   not be flagged. `uncertain` is first class (hand in frame, low confidence) so we stay quiet
   instead of crying wolf.
5. **Debounce before speaking.** A status is published only after N consecutive agreeing frames;
   uncertain frames neither advance nor reset the count. The pipeline emits *events on change*.
6. **We emit typed errors, not sentences.** The guidance agent owns wording and tone and decides
   whether to interrupt. We say what is wrong, where, and how sure we are.
7. **Evaluation is a deliverable.** Labeled cases plus metrics (catch rate, false alarm rate, error
   type accuracy, later latency) exist before any model tuning, so every change is measurable.
8. **Proposed (not yet built): fixed camera + fiducial markers on the baseplate** (e.g. ArUco) to map
   pixels to the stud grid. This turns a hard 3D problem into a mostly 2D one with known scale.

## 2. Data flow

```
camera frame
   │
   ▼
Detector (pluggable: VLM / classical / YOLO)     -> SceneState (JSON)
   │
   ▼
verify(scene, BuildSpec, current_step)           -> VerificationResult (per frame)
   │
   ▼
StatusDebouncer (N consecutive frames)           -> event only when stable status changes
   │
   ▼
MonitorPipeline: advances to next step on a stable `correct`
   │
   ▼
Guidance agent (teammate)  <- typed errors, pending pieces, confidence
```

## 3. Conventions

- **Grid:** `x`, `y` = stud coordinates of a piece's anchor stud (minimum corner at rotation 0) on the
  baseplate; `layer` 0 is on the baseplate. `rotation` in degrees, multiples of 90.
- **Symmetry:** 2x2 looks identical at every 90 degrees, 2x4 at 180. Handled in `rotation_equivalent`.
- **Piece types** are strings like `brick_2x4`; the naming scheme needs team agreement.

## 4. Error taxonomy

| error_type | meaning |
|---|---|
| `wrong_orientation` | right piece, right place, wrong rotation |
| `wrong_color` | right piece type and place, wrong color |
| `wrong_piece` | right place, different piece type |
| `wrong_position` | right piece, wrong place |
| `missing_piece` | a piece from an *earlier* step is gone |
| `extra_piece` | piece not expected now; `detail: belongs_to_step_k` if it is from a later step |

Pieces of the *current* step that are not placed yet are reported in `pending`, not as errors.

## 5. Fit with the rest of the repo

Today's repo: a Flask backend in `Python/` (`server.py`, `downloadLegoInstructions.py`) and a
React/Vite frontend in `frontend/` that downloads a LEGO set's instruction PDFs from Brickset.
The vision module lives in `Python/jarvis_vision/` so `server.py` can import it directly.

- **HTTP:** `jarvis_vision/api.py` is an optional Flask blueprint, `POST /api/vision/verify`.
  Enable with `from jarvis_vision.api import vision_bp` + `app.register_blueprint(vision_bp)`
  in `server.py`. The frontend's Vite proxy already forwards `/api` to Flask.
- **Ground truth gap (important):** the instruction PDFs the app downloads are images. A
  `BuildSpec` (which pieces, where, in which step) has to be *derived* from them. That conversion is
  the biggest open problem between "we have instructions" and "we can verify a build", and it needs an
  owner. Options: a vision-language model reading each instruction page into a `BuildSpec` (reviewed by
  a human for the first builds), or hand-authored specs for a few small sets while the converter is built.
  `examples/builds/tiny_tower.json` is hand-written and only shows the target format.

## 6. What exists today vs. what does not

Implemented and tested (stdlib only, Flask for the optional API): schemas, data models, verifier,
debouncer, pipeline, replay detector, evaluation harness, HTTP blueprint, a tiny example build and
19 hand-labeled eval cases.

**Not implemented:** any real detector, camera capture, pixel-to-grid calibration, hand detection,
real data. The eval cases are synthetic scenes; they test verification logic, not perception.

## 7. Roadmap

| Milestone | Outcome |
|---|---|
| M0 (this PR) | Contracts, verifier, eval harness, tests |
| M1 | Team signs off on schemas and step format; one real Brickset set converted to a `BuildSpec` |
| M2 | Data capture: photos of every step of one real build, correct and deliberately wrong |
| M3 | First real detector (baseline) emitting `SceneState`; end-to-end demo on a webcam |
| M4 | Calibration (fiducials), hand detection, tuned thresholds on real data |
| M5 | Latency work, local fine-tuned detector, second task beyond LEGO |

## 8. Open questions for the team

1. Who owns turning instruction PDFs into a `BuildSpec`, and which set do we start with?
2. Camera hardware, mounting and latency target?
3. Hosted model APIs vs. local models vs. hybrid (cost, offline use, privacy)?
4. How should the guidance agent consume results: function call, queue, HTTP, shared state?
5. Is the piece vocabulary (types, colors) a fixed set from the start?
6. Tuning defaults to revisit with real data: `min_piece_confidence=0.5`, `uncertain_below=0.65`, debounce 3 frames.
