# JARVIS Vision: Design (v0.2, proposal)

Scope: **computer vision and scene understanding**, and **live monitoring, evaluation and correction**.
JARVIS must work for many hands-on tasks, not only LEGO. LEGO is the first task, so the design keeps a
**domain-neutral core** and puts everything task-specific behind small adapters.
Everything here is a proposal for the team to challenge.

## 1. Direction (the decisions)

1. **Contract first.** The vision module talks to the rest of JARVIS through three JSON documents
   (`schemas/`): `BuildSpec` (ground truth), `SceneState` (what the camera sees) and `VerificationResult`
   (what we tell the guidance agent). Agreeing on these unblocks every teammate before any model exists.
2. **A domain-neutral core.** Everything is an **entity**: a `kind`, free-form `attributes`, a `location`
   and an optional `orientation`. A `Domain` (see `domains.py`) says what "same place" and "same
   orientation" mean. LEGO is one domain; the toy breadboard example (`examples/builds/led_circuit.json`)
   runs through the same verifier unchanged. A new task adds a Domain plus adapters, not new core code.
3. **Perception and verification are separate.** Detectors turn pixels into a `SceneState`; the verifier
   *diffs* that structure against the `BuildSpec`. It is not a vision model's opinion of "does this look
   right". Research supports this: general vision-language models are weak at fine-grained assembly
   state (best F1 about 41% in LEGO Co-builder; about half the questions right in LEGO-Puzzles, vs over
   90% for people). Use them for conversation and coarse open-ended checks, not as the judge.
4. **State-aware perception.** The best-supported detector design (StateYOLO, ISMAR 2023) treats a task as
   a graph of states and tells the detector the previous state, so it only has to separate the current
   state from its neighbours. It confirms results by voting over about a second of frames. Our verifier
   plus debouncer follow the same idea. Known gap: mistakes outside the graph, which we handle with typed
   errors rather than by listing every wrong state.
5. **Ground truth comes from machine-readable sources where they exist.** For LEGO, LDraw / BrickLink
   Studio files carry explicit steps and part positions (LDraw's Official Model Repository, CC BY 4.0).
   Turning instruction-manual PDFs into plans is a research problem in its own right (MEPNet reached
   roughly 83-97% per-component accuracy, with 3D models and camera parameters as inputs).
6. **Four statuses, not two.** `correct`, `in_progress`, `incorrect`, `uncertain`. `in_progress` matters:
   while a user is still working on a step, missing items are expected and must not be flagged.
   `uncertain` is first class (hand in frame, low confidence) so we stay quiet instead of crying wolf.
7. **Debounce before speaking.** A status is published only after N consecutive agreeing frames; uncertain
   frames neither advance nor reset the count. The pipeline emits *events on change*.
8. **We emit typed errors, not sentences.** The guidance agent owns wording and tone and decides whether
   to interrupt.
9. **Evaluation is a deliverable.** Labeled cases plus metrics (catch rate, false-alarm rate, error-type
   accuracy, later latency) exist before any model tuning, and must be run on real photos.

## 2. Data flow

```
build file (LDraw / Studio / recipe / manual)  --adapter-->  BuildSpec  (once per task)

camera frame
   |
   v
Detector (domain-specific: trained detector, VLM for coarse checks)  -> SceneState (JSON)
   |
   v
verify(scene, BuildSpec, current_step) using the Domain's rules      -> VerificationResult
   |
   v
StatusDebouncer (N consecutive frames)                               -> event only when state changes
   |
   v
MonitorPipeline: advances to the next step on a stable `correct`
   |
   v
Guidance agent (teammate)  <- typed errors, pending items, confidence
```

## 3. Conventions

- **Entity:** `kind`, `attributes` (compared for equality), `location` (tuple, meaning defined by the
  domain), `orientation` (degrees, or null if it does not matter), `confidence`.
- **LEGO domain:** `kind` like `brick_2x4`; `attributes` = `{"color": ...}`; `location` = `[x, y, layer]`
  where x, y are the stud coordinates of the anchor stud (lowest x, lowest y) and layer is the height of
  the part's bottom above the baseplate **in plate units** (a brick is 3, so a brick stacked on a brick is
  layer 3); `orientation` = rotation in degrees, a multiple of 90, where 0 means the longer side runs
  along x. 2x2 looks identical at every 90 degrees and 2x4 at 180 (`rotation_equivalent`).
- **Schema versions:** 0.2.0 is current. Schema 0.1 LEGO shorthand (`piece_type`, `color`, `x`, `y`,
  `layer`, `rotation`, and a `pieces` list) is still read as LEGO.

## 4. Error taxonomy

| error_type | meaning |
|---|---|
| `wrong_orientation` | right item, right place, wrong orientation |
| `wrong_attribute` | right kind of item and place, an attribute differs; `detail` names it (e.g. `color`, `value`) |
| `wrong_kind` | right place, different kind of item |
| `wrong_location` | right item, wrong place |
| `missing_item` | an item from an *earlier* step is gone |
| `extra_item` | item not expected now; `detail: belongs_to_step_k` if it is from a later step |

Items of the *current* step that are not there yet are reported in `pending`, not as errors.

## 5. Fit with the rest of the repo

Backend: Flask in `Python/` (`server.py`, `downloadLegoInstructions.py`). Frontend: React/Vite in
`frontend/`, which proxies `/api` to Flask. The vision module lives in `Python/jarvis_vision/`.
`jarvis_vision/api.py` is an optional blueprint, `POST /api/vision/verify`; enable it with
`from jarvis_vision.api import vision_bp` + `app.register_blueprint(vision_bp)` in `server.py`.

## 6. What exists today vs. what does not

Implemented and tested (stdlib only; Flask for the optional API): schemas, domain-neutral data models,
domain layer (generic + LEGO), verifier, debouncer, pipeline, replay detector, evaluation harness, HTTP
blueprint, command-line check tool, an LDraw-to-`BuildSpec` converter (upright, axis-aligned parts from a table of
common bricks, plates and tiles; sub-models expanded in place), a LEGO example build, a non-LEGO toy example, 19 hand-labeled eval cases.

**Not implemented:** any real detector, camera capture, hand detection, calibration, real data.

**Unverified assumptions in the LDraw converter:** the official library spec confirms up is -y and that
parts with studs have their origin at the top of the body, centered on the studs. The stud size (20 LDU),
heights (brick 24, plate 8) and that a rectangular brick's long side runs along x come from the standard
LDraw conventions but were not re-checked against a real model file. Run the converter on a real model
before trusting it, and compare a few positions by hand. The eval cases are synthetic scenes; they test
verification logic, not perception.

## 7. Roadmap

| Step | Outcome |
|---|---|
| 1 (done) | Domain-neutral contract (entities, domains), schema 0.2 |
| 2 (done, needs a real-file check) | LEGO ground-truth adapter: LDraw file -> `BuildSpec` (`jarvis_vision/ldraw.py`) |
| 3 | Data pipeline: capture protocol, synthetic renders from the same files, labeling tool |
| 4 | Baselines on real photos (vision-language model vs. trained detector), scored by the eval harness |
| 5 | State-aware detector with hands and occlusion in the training data |
| 6 | Live loop: camera input, smoothing, step advance, latency, hand-off to the main model |
| 7 | Second domain (non-LEGO) with its own adapters, to find what the core still gets wrong |
| 8 | Evaluation on real data throughout |

## 8. Open questions for the team

1. Which build do we target first, and do we have it as an LDraw file (.ldr / .mpd)?
2. Camera hardware, mounting and latency target?
3. Hosted model APIs vs. local models vs. hybrid (cost, offline use, privacy)?
4. How should the guidance agent consume results: function call, queue, HTTP, shared state?
5. Who owns each domain adapter as new tasks are added?
6. Defaults to revisit with real data: `min_entity_confidence=0.5`, `uncertain_below=0.65`, debounce 3 frames.

## Sources

- LEGO Co-builder (VLMs on assembly state): https://arxiv.org/abs/2507.05515
- LEGO-Puzzles (MLLM spatial reasoning): https://huggingface.co/papers/2503.19990
- State-Aware Configuration Detection (ISMAR 2023): https://immersive-technology-lab.github.io/projects/stateawareconfigdetection/assets/ismar23_stanescu.pdf
- MEPNet (manual to machine plan): https://arxiv.org/pdf/2207.12572
- PREGO (online procedural mistake detection): https://openaccess.thecvf.com/content/CVPR2024/html/Flaborea_PREGO_Online_Mistake_Detection_in_PRocedural_EGOcentric_Videos_CVPR_2024_paper.html
- LDraw Official Model Repository: https://www.ldraw.org/article/593
- LDraw library requirements (origin, up = -y): https://library.ldraw.org/documentation/3
