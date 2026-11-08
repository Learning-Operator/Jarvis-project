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

## When JARVIS speaks

| Trigger | Says |
|---|---|
| Step starts | The step instruction |
| Vision: mistake | Advice about it |
| Vision: mistake fixed | What is still to place |
| User speaks | An answer, always |
| No progress for `idle_after` s (default 30) | A hint |
| Last step correct | Build complete |

Plain progress and hand-in-frame produce no speech. The pipeline already smooths frames and
reports only state changes, so the model is called a few times per step, not per frame.

## Plugging things in

- **Detector:** anything with `detect(frame, timestamp) -> SceneState`, wrapped in `MonitorPipeline`.
- **Gate:** optional `update(frame) -> bool`, e.g. `preprocess.FrameGate`.
- **Advisor (main model):** `name` + `advise(AdviceRequest) -> str`. The request has the build,
  step, latest result, what the user said and recent history. If it raises or returns nothing,
  the rule-based `fallback_advice` answers instead, so the loop never stalls.
- **Outputs:** any callable taking a `LoopEvent`. `ConsoleOutput` and `JsonlLog` (every event with
  `timings_ms`, for latency analysis) are included.

## Limits (next phases)

- The advisor is called on the loop's thread, so a slow model delays frame processing.
  Phase 3 moves it off the loop.
- `MonitorPipeline` drops uncertain frames, so "I can't see the build" is never reported.
- LEGO-style builds only: `verify` needs exact items, which plain-language instructions lack.

Phases: 1 engine (this) · 2 real camera · 3 Gemini and voice · 4 UI.
