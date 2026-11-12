# Live loop (`Python/jarvis_loop/`)

Connects the pieces into one running assistant: camera frames and speech in, advice out.

```
camera → FrameGate → MonitorPipeline ──(state changed)──┐
mic → transcript ──────────────────────(user spoke)─────┼→ LoopEngine → advice → outputs
timer ─────────────────────────────(no progress)────────┘
```

## Try it (no camera, mic or model needed)

From `Python/`:

```bash
python -m jarvis_loop.demo                                   # tiny_tower
python -m jarvis_loop.demo examples/builds/led_circuit.json  # non-LEGO
python -m jarvis_loop.demo --verbose --log loop.jsonl        # + vision status, + timing log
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
- **Gate:** optional `update(frame) -> bool`, e.g. `preprocess.FrameGate`.
- **Advisor (main model):** `name` + `advise(AdviceRequest) -> str`. The request has the build,
  step, latest result, what the user said and recent history. If it raises or returns nothing,
  the rule-based `fallback_advice` answers instead, so the loop never stalls.
  `model.GeminiAdvisor` is the real one.
- **Speech:** anything that puts text on the `speech` queue given to `run_live`. Call the engine
  from one thread only; the microphone's callback runs on another, which is why it uses a queue.
- **Outputs:** any callable taking a `LoopEvent`. `ConsoleOutput` and `JsonlLog` (every event with
  `timings_ms`, for latency analysis) are included.

## Limits (next phases)

- The advisor is called on the loop's thread, so frames wait while the model answers. The Gemini
  call is capped at 15 s with one retry, then the rules answer.
- Output is text only: JARVIS does not speak aloud yet.
- `--gemini` and `--mic` have been tested with a fake model and synthesized speech, not yet with a
  real API key or a real microphone.
- `MonitorPipeline` drops uncertain frames, so "I can't see the build" is never reported.
- LEGO-style builds only: `verify` needs exact items, which plain-language instructions lack.
- `FrameGate` measures motion in grayscale. A red brick on a green plate has almost the same
  brightness, so a change with no hand in view (a brick sliding, a color-only change) may not
  re-trigger a check. Placing a brick by hand does trigger it.

Phases: 1 engine · 2 real camera · 3 Gemini and voice (this) · 4 UI. What was fixed along the way: [FIXES.md](FIXES.md).
