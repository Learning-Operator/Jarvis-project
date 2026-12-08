# Live loop (`Python/jarvis_loop/`)

Connects the pieces into one running assistant: camera frames and speech in, advice out.

```
camera → FrameGate → MonitorPipeline ──(state changed)──┐
mic → transcript ──────────────────────(user spoke)─────┼→ LoopEngine → advice → outputs
timer ─────────────────────────────(no progress)────────┘
```

The loop follows two kinds of task:

| Task | Comes from | Checked by |
|---|---|---|
| Exact build (`examples/builds/`) | a build spec with every part and position | measuring: detector + verifier |
| Plain-language plan (`examples/instructions/`) | `jarvis_instructions`, from what the user typed | the vision model judging a photo against the step's `expected_result` |

## On the web page

The whole assistant in the browser, using the browser's camera and microphone:

```bash
cd Python && python server.py        # needs GEMINI_API_KEY in .env (see the main README)
cd frontend && npm install && npm run dev      # then open http://localhost:5173
```

1. Under **What do you want to do?** type a task and press **Plan it** (needs the instruction model's
   server), or load a saved example (needs nothing).
2. Under the plan, press **Start live guidance** and allow the camera.
3. Work. Jarvis reads each step aloud, looks when your hands are away and the table is still, and
   says what to fix. The badge under the camera shows its last verdict and what it saw.
4. Type a question, or press **Talk instead**, speak, and press **Stop and send** (transcribed on the
   server with Whisper). **Look now** makes Jarvis check at once. **This step is done** moves on when
   the camera cannot see the result.

The page talks to `jarvis_loop/api.py` (`/api/loop/...`, documented at the top of that file): it
creates a session for the plan, sends about one camera frame a second, and shows the events that
come back. If the status line says live guidance is off, the server has no `GEMINI_API_KEY`.

## Try it (no camera, mic or model needed)

From `Python/`:

```bash
python -m jarvis_loop.demo                                   # tiny_tower
python -m jarvis_loop.demo examples/builds/led_circuit.json  # non-LEGO
python -m jarvis_loop.demo --verbose --log loop.jsonl        # + vision status, + timing log
python -m jarvis_loop.demo --plan examples/instructions/paper_airplane.json   # a plain-language plan
python -m unittest tests.test_loop
```

The demo builds every step, makes one mistake, asks a question, puts a hand in the way,
fixes the mistake, and waits long enough for an idle hint.

## Run it on a webcam

The camera path uses `ColorGridDetector`, which sees **flat builds only** (nothing stacked), so use
`examples/builds/flat_demo.json` or another flat build.

1. Print the marker sheet at 100% scale and put the baseplate inside the markers:
   `python -m jarvis_vision.preprocess sheet sheet.png --studs-x 16 --studs-y 16`
2. Calibrate once and save it:
   `python -m jarvis_loop.live examples/builds/flat_demo.json --studs-x 16 --studs-y 16 --save-calibration cal.json`
3. Next time: `python -m jarvis_loop.live examples/builds/flat_demo.json --calibration cal.json --log loop.jsonl`

Type a line and press Enter to talk to JARVIS, `c` to save the
current frame and its top-down view to `snapshots/`, `q` to quit. `--video file.mp4` replays a
recording instead of the camera, with repeatable timestamps.

A frame is checked only when the table has been still for `--still-frames` frames (default 5)
after something moved. Because that already filters noise, the pipeline runs with
`stable_frames=1` here.

### Main model and microphone

```bash
pip install -r requirements.txt          # sounddevice and faster-whisper are only needed for --mic
python -m jarvis_loop.demo --gemini      # no camera or mic: the scripted build, worded by Gemini
python -m jarvis_loop.live examples/builds/flat_demo.json --calibration cal.json --gemini --mic
```

- `--gemini`: advice comes from the main model (`GEMINI_MODEL`, default `gemini-3.8-flash`) through
  `jarvis_vision.llm_guidance`. It needs `GEMINI_API_KEY` in the environment or a `.env` file, and
  refuses to start without it. Each event shows who wrote it: `[speech, gemini-3.8-flash]`, or
  `[speech, fallback]` when the model failed and the rules answered instead. The model only words
  the advice; whether a step is right is still decided by the verifier.
- `--mic`: `jarvis_vision.audio_narration` records what you say and transcribes it with Whisper tiny
  once you pause for `--pause` seconds (default 1.5). The first run downloads the model (about 75 MB).
  Typing still works. In a noisy room raise `--silence-threshold` (default 20).

### Follow a generated plan (typed task to finished task)

```bash
python -m jarvis_instructions "help me replace a bike inner tube" > plan.json   # the instruction model
python -m jarvis_loop.live --plan plan.json --gemini --mic                       # the loop follows it
python -m jarvis_loop.live --task "help me replace a bike inner tube" --gemini   # both in one go
```

- No calibration or markers: point the camera at the workspace.
- Each time the table settles after something moved, one photo goes to the vision model with the
  current step and its `expected_result`. It answers done / mistake / in progress / unclear.
  Done moves to the next step; a mistake is explained with a fix; the other two say nothing.
- This always needs `GEMINI_API_KEY`, with or without `--gemini` (which only chooses who words
  the advice). `--task` also needs the instruction model's server running
  (see `docs/instructions/README.md`); a vague request stops with the model's questions.
- It is the model's judgement of one photo, not a measurement, and some steps cannot be seen
  ("switch the power on"). Type `n` to say a step is done and move on.
- Looks are at least `--check-every` seconds apart (default 4) to stay inside API limits; the
  free tier allows only about 20 requests a day per model.
- Before step 1 JARVIS reads out the goal, the materials, the safety notes and the assumptions.

### First real run: checklist

- [ ] `c`, then open the `_topdown.jpg`: is the grid square and straight, studs on cell centres?
- [ ] Empty plate: `--verbose` shows `in_progress` for step 1, no extra items.
- [ ] Place step 1 correctly: "Step 2 of 3" within about a second of taking your hand away.
- [ ] Wrong color on purpose: a "Wrong color" message.
- [ ] Wave a hand over the plate: nothing is reported while it moves.
- [ ] Unplug the camera: "I lost the camera feed."
- [ ] `--mic`: say "is this right?" and stop; `YOU: Is this right?` appears about `--pause` seconds later.
      Stay quiet for a minute: nothing appears.
- [ ] `--gemini`: the answer ends with the model name, not `fallback`. If it says `fallback`,
      `--log loop.jsonl` records the reason in `detail`.
- [ ] Note what failed and the lighting; colors are the most likely problem
      (see `jarvis_vision.capture` for measuring real colors).

## When JARVIS speaks

| Trigger | Says |
|---|---|
| Step starts | The step instruction |
| Vision: mistake | Advice about it |
| Vision: mistake fixed | What is still to place |
| User speaks | An answer, always |
| No progress for `idle_after` s (default 30) | A hint |
| Last step correct | Build complete |
| Detector fails (bad frame, network) | A warning, once per failure; the loop keeps running |
| Camera lost | A warning |

Plain progress and hand-in-frame produce no speech. The pipeline already smooths frames and
reports only state changes, so the model is called a few times per step, not per frame.

## Plugging things in

- **Detector:** anything with `detect(frame, timestamp) -> SceneState`, wrapped in `MonitorPipeline`.
- **Plan judge:** anything with `judge(frame, plan, step) -> {"state", "confidence", "seen",
  "problem", "fix"}`, wrapped in `plan.PlanPipeline`. `plan.GeminiStepJudge` is the real one.
- **Gate:** optional `update(frame) -> bool`, e.g. `preprocess.FrameGate`.
- **Advisor (main model):** `name` + `advise(AdviceRequest) -> str`. The request has the build,
  step, latest result, what the user said and recent history. If it raises or returns nothing,
  the rule-based `fallback_advice` answers instead, so the loop never stalls.
  `model.GeminiAdvisor` is the real one.
- **Speech:** anything that puts text on the `speech` queue given to `run_live`. Call the engine
  from one thread only; the microphone's callback runs on another, which is why it uses a queue.
- **Outputs:** any callable taking a `LoopEvent`. `ConsoleOutput` and `JsonlLog` (every event with
  `timings_ms`, for latency analysis) are included.

## Fast corrections (breadboard)

For breadboard plans (made by `jarvis_circuit`, e.g. `examples/circuits/blink_led.json`) with a fixed
overhead camera, mistakes are found by geometry, not by a model, and the fix is spoken at once:
"Move the LED one hole left, to d5 and d6."

```
settled frame → board.BoardGrid (holes ↔ pixels, from 4 corner holes)
              → change.ChangeDetector (what changed, in LAB, top-down; which holes)
              → fastcheck.FastChecker (expected holes from the plan's circuit → jarvis_circuit.compare)
              → done / mistake + correction / in_progress  ── published at once, spoken as is
              → nothing it can explain → the vision model, as before (on a hole-labelled crop if asked)
              → the vision model checks the fast verdict afterwards, off the request thread
```

- **Map the board once.** Give the image positions of the centres of holes **a1, aN, jN, j1** (N = last
  column), in that order: `--board-corners "x,y x,y x,y x,y"` (terminal; `--save-board b.json` keeps it,
  `--board b.json` reuses it), or `"board": {"corners": [...], "image_size": [w, h]}` when creating a web
  session. The board type (half 30 columns, full 63, mini 17) comes from the circuit.
- **What changed.** Each settled frame is compared with the last one (what just happened: box and crop)
  and with the frame at the start of the step (everything the step added, wherever it now is, so a
  moved part shows whole). Lightness counts half, so color-only changes are seen and lighting drift is not.
- **Right or wrong.** Leg holes are read from blob ends (resistors, wires) or fitted to the blob's centre
  (an LED dome hides its legs). `jarvis_circuit.compare` decides by connections: another hole in the same
  5-hole strip is fine. A leg in another strip is a mistake unless the whole step joins the same pins
  *and* no other step relies on that strip (later instructions name the planned holes).
- **The fix.** Templates of about ten words: one/N holes left/right (as the camera sees it), across the
  gap, wrong row (strip vs rail), move the whole part, flip the LED. The engine speaks a vision mistake
  that carries a fix directly; there is no advisor call (this also applies to a model judge's own `fix`).
- **Output.** A mistake is an `advice` event (trigger `vision`, source `board check`) with the fix as
  `text`, plus `correction: {part, pin, seen_at, should_be, say, box, confidence}` (`box` in the frame's
  pixels). Session state has `fast` and `correction`. Every event has `timings_ms.settle_to_event`.
- **The model afterwards.** Model looks run on a worker thread (web: their events come back with the
  next response the page gets; terminal: drained between frames). A model that is at least 0.8 sure a
  board-check "mistake" is in fact done overrules it; otherwise its opinion is only logged
  (`status` event, source `model check`).
- **Judges.** `JARVIS_JUDGE_PROVIDER=ollama|openai|gemini` (default: the main model's provider);
  `JARVIS_VISION_MODEL` for Ollama (default `qwen2.5vl:7b`); `JARVIS_JUDGE_CROP=1` judges the
  hole-labelled crop of the change instead of the whole frame.

**The 1.5 s budget.** Processing from the settled frame to the event takes tens of milliseconds on
synthetic frames (see `python -m jarvis_loop.fastdemo`); that is not a camera measurement. Most of the
budget goes to noticing that the board is still: `FrameGate` needs `still_frames` quiet frames. The page
sends four frames a second (`FRAME_EVERY_MS` = 250, never two requests at once) with `still_frames=3`,
about 0.75 s before a check (it was one a second with `still_frames=2`, about 2 s, over budget). The terminal runner reads the camera at
its own rate (30 fps: 5 still frames ≈ 0.17 s).

**Limits.** A reversed LED cannot be seen from straight above (the dome hides the legs), so "flip the
LED" is only said when an observation says which leg is where. Removed parts, parts the step does not
place and non-build steps (upload, test) go to the model. Only the synthetic frames in the tests have
been checked; nothing has been run on a real camera, real Ollama or real photos yet.

## What changed in the view (any task)

For plans that are not a mapped breadboard (paper folding, LEGO, furniture, anything), the scene
watcher (`jarvis_loop/scene.py`) finds what changed in the camera view and hands it to the vision model.
It is on by default in web sessions (`"watch": false` turns it off) and in `live --plan` (`--no-watch`).

```
settled frame → scene.SceneWatcher (LAB difference with the last look and with the step's start, a few ms)
              → nothing changed since the last look → the model is not asked
              → the model sees one picture: the whole view with the change boxed in yellow,
                then that area at the step's start and now, zoomed
              → a mistake comes back as problem + fix, spoken as is, with correction.box
              → the live page outlines the box on the camera view
```

- **Fewer, faster looks.** The model is asked only when the view changed, so the usual 4 s between
  looks drops to 1 s in web sessions: a part put down right after a look is judged at once.
- **Misplaced parts.** Comparing with the step's start shows each part where it is now; the before panel
  shows that spot empty. The prompt asks for where the part is and where it should go.
- **Lighting.** Lightness counts half and is matched first: a light flicker or a cloud is not a change.
  More than 60% of the view changing (camera bumped) gives no box; the model sees the whole frame.
- **Try it:** `python -m jarvis_loop.scenedemo` (scripted, no model), or `--judge ollama|openai|gemini`
  to time a real model on the same frames; `--save out/` writes what the model was shown.
- **Who names the parts.** `JARVIS_RECOGNIZER=ollama|openai|gemini` picks the model behind
  `/api/vision/recognize` (and step-check, sizes, designs), so the local Qwen-VL can name parts too.

## Measured: local Qwen vision models (RTX 5080 laptop, 16 GB; Ollama 0.40.21)

Run on 2026-12-07 with the `scenedemo` frames (drawings, 640x480), not photos. Numbers are per call, model warm.

| What | qwen2.5vl:7b | qwen3-vl:8b |
|---|---|---|
| Load on first call | 15 s | (similar) |
| Step check (`judge_prompt`, whole frame) | 3.3-3.5 s, ~1,400 in / 45 out tokens | 6-26 s: it thinks even with `think: false`, 300-2,000 out tokens |
| Step check on the three-panel change picture | 2.6-2.7 s | 26 s, ran out of tokens |
| One yes/no question, 6 out tokens | 2.1-2.4 s (the floor: the image always costs ~1,000 tokens, whatever its size) | - |
| Naming parts (`JARVIS_RECOGNIZER=ollama`) | 3.2-3.6 s, both blocks found with usable boxes | - |

**Accuracy on the misplaced block (80 px gap where the step says "touching").** Both models answered
"done" with the step prompt, whole frame or change picture, with confidence 1.0: the expected result in the
prompt wins over what is in the picture. Listing the step's common mistakes as checks first, or describing
before deciding, did not help. Asked one neutral question with no step text ("is mat visible between the
blocks?"), qwen2.5vl:7b answered right on both frames; asked three questions at once it got the gap wrong.
Its part boxes were close to the truth (within ~0.05 of the frame).

**What this means for the live loop.** A 7-8B local model is fast enough (2-3.5 s) but should not be asked
"is the step done?" with the expected result in front of it. More promising: ask it only to find the step's
parts (boxes, which it does well), and decide gaps, sides and distances in code from those boxes, as the
breadboard check does from holes. qwen3-vl:8b is not usable for live checks through Ollama as is (it thinks).
OpenAI and Gemini have not been timed yet (no key on this machine).

**Built: the layout judge** (`jarvis_loop/layout.py`, `JARVIS_JUDGE_LAYOUT=1`, any provider). Each step's
expected result becomes a few checks between named parts ("red block touching blue block, on its right"),
worked out once per step by the model as text (or read from `plan.meta["layout_checks"]`), ahead of time in
web sessions. Each look asks the model only where the parts are; code decides the checks and words the fix.
Steps with no layout to check (a fold) go to the usual judge.

With qwen2.5vl:7b on the demo frames: 20 of 20 states right over four runs (empty, blue placed, red not yet,
red with a gap, red touching); the gap comes back as "There is a gap between the red block and the blue block.
Slide the red block left until it touches the blue block." Per look 2.6-3.3 s; working out the checks
2.5 s per step, once. Try it: `python -m jarvis_loop.scenedemo --judge ollama --layout`.

## How to test (Ertan)

**1. Unit tests and the synthetic demo** (no camera, model or key):

```bash
cd Python
pip install flask flask-cors python-dotenv requests numpy opencv-python-headless jsonschema
python -m unittest discover -s tests
python -m unittest tests.test_loop_board tests.test_loop_change tests.test_loop_fast tests.test_loop_judges tests.test_loop_bench
python -m jarvis_loop.fastdemo --save demo_frames --log demo.jsonl   # blink_led with two mistakes; frames + labelled crops
```

**2. Ollama and the Qwen vision model** (on the GPU machine):

```bash
ollama pull qwen2.5vl:7b          # check the tag exists: https://ollama.com/library/qwen2.5vl (or try qwen3-vl:8b)
ollama run qwen2.5vl:7b "hi"      # loads it once; the judge keeps it loaded (keep_alive 30m)
```

`.env` in `Python/` (or the environment):

```
JARVIS_JUDGE_PROVIDER=ollama      # who looks at photos: ollama | openai | gemini
JARVIS_VISION_MODEL=qwen2.5vl:7b  # the Ollama tag you pulled
JARVIS_JUDGE_CROP=1               # judge the hole-labelled crop of the change (optional)
JARVIS_JUDGE_LAYOUT=1             # the model only finds parts; code checks where they are (jarvis_loop.layout)
JARVIS_RECOGNIZER=ollama          # who names the parts in a photo (/api/vision/recognize, sizes, designs):
                                  # gemini (default) | ollama (same JARVIS_VISION_MODEL) | openai
OLLAMA_HOST=http://localhost:11434
GEMINI_API_KEY=...                # only for the gemini judge and for --gemini advice
OPENAI_API_KEY=...                # only for the openai judge (JARVIS_MAIN_PROVIDER=openai for advice)
```

**3. Live on the breadboard** (terminal):

```bash
python -m jarvis_circuit plan examples/circuits/blink_led.json > plan.json
python -m jarvis_loop.live --plan plan.json --camera 0 --still-frames 5 --log loop.jsonl \
    --board-corners "x,y x,y x,y x,y" --save-board board.json        # a1, a30, j30, j1 in camera pixels
```

To find the corners: press `c` while it runs to save a frame to `snapshots/`, open it in any image
viewer that shows pixel coordinates, and read the centres of holes a1, a30, j30, j1. Next time use
`--board board.json`. Do not move the camera or the board afterwards.

**4. Stage ~20 photos and run the bench.** Same camera position and lighting as the live run, the
board mapped once. Take one photo per board state, named in order, for example:

- `00_empty.jpg`, then each correct state: `01_r1_ok.jpg`, `03_led_ok.jpg`, `05_w1_ok.jpg`, `07_gnd_ok.jpg`
- about 12 mistakes, each built on the correct state before it: resistor leg one column off, two
  columns off, across the gap; LED shifted one hole; one LED leg off; LED reversed; LED across the
  gap; ground jumper in the wrong rail; jumper in a strip instead of the rail; jumper one column off
- 2-3 hard cases: a hand still in view, a part lying loose on the board, a different light

`labels.json` next to them (format in `jarvis_loop/bench.py`):

```json
{"circuit": "examples/circuits/blink_led.json",
 "board": {"corners": [[x, y], [x, y], [x, y], [x, y]], "image_size": [w, h]},
 "photos": [
   {"file": "01_r1_ok.jpg", "before": "00_empty.jpg", "step": 1, "expected": "done",
    "holes": {"R1": {"1": "c1", "2": "c5"}}},
   {"file": "02_r1_off.jpg", "before": "00_empty.jpg", "step": 1, "expected": "mistake",
    "holes": {"R1": {"1": "c1", "2": "c6"}}, "should_be": "c5"}
 ]}
```

```bash
python -m jarvis_loop.bench photos/ --judges board,ollama,openai,gemini --runs 3 --json bench.json \
    --price openai=IN,OUT --price gemini=IN,OUT          # your prices per million tokens; omit for no cost
python -m jarvis_loop.bench photos/ --judges ollama --crop     # the same on the labelled crops
```

It prints p50/p95 latency, accuracy, tokens per photo and cost per judge, and for `board` how often
it read the right holes and named the right fix.

**5. Hardware acceptance check.** Live, on the real board, make the 10 mistakes from the list above one
at a time (put the part in wrong, take your hand away, wait, then fix it). Pass when:

- Jarvis starts saying the fix within **1.5 s** of the board going still, all 10 times (film it with a
  phone, or add the frame interval and still frames to `settle_to_event` in `loop.jsonl`);
- the fix names the right hole about **8 times in 10**.

Write down what failed, the lighting and the camera angle.

## Limits (next phases)

- The advisor is called on the loop's thread, so frames wait while it answers (the Gemini call is
  capped at 15 s with one retry, then the rules answer). Vision mistakes that come with a fix skip
  the advisor, and the vision model's looks run on a worker thread (see Fast corrections).
- Spoken output is on the web page only (the browser's voice); the terminal prints text.
- The HTTP API follows plans only. Exact LEGO builds with marker calibration run from the terminal.
- Web sessions live in the server's memory: one server process, lost on restart.
- `--gemini` and `--mic` have been tested with a fake model and synthesized speech, not yet with a
  real API key or a real microphone.
- `MonitorPipeline` drops uncertain frames, so "I can't see the build" is never reported.
- Plan steps are judged from a single photo with no smoothing over frames, so a wrong "done" is
  possible; `n` and the confidence threshold (0.6) are the safeguards.
- The scene watcher has been tested on synthetic frames only. It assumes a still camera; a hand
  still in view when the table settles is boxed as a change.
- The plan path has been tested with a fake vision model and a stand-in instruction server, not
  yet with real Gemini, real Ollama or a real camera.
- `FrameGate` measures motion in grayscale. A red brick on a green plate has almost the same
  brightness, so a change with no hand in view (a brick sliding, a color-only change) may not
  re-trigger a check. Placing a brick by hand does trigger it.

Phases: 1 engine · 2 real camera · 3 Gemini and voice · 3b generated plans · 4 output API for the web page · 5 fast breadboard corrections · 6 what changed in the view, for any task (this). What was fixed along the way: [FIXES.md](FIXES.md).
