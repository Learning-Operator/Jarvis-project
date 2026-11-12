# What was fixed in the live loop and the modules it uses

A record of the bugs found while integrating the system, and what was done about each.
Newest first.

## The loop on the web page (branch `loop-live-ui`)

The page showed each module's own output (recognised parts, the generated plan) but nothing from
the main model or the loop, and nothing was spoken.

| Gap | What was added |
|---|---|
| No server route for the loop. | `jarvis_loop/api.py`, registered in `server.py`: start a session for a plan, send camera frames, send typed or recorded speech, confirm a step. Every answer carries the loop's events. |
| No screen for the main model's output. | `frontend/src/LivePanel.jsx` under the task planner: camera view, the current step and progress, a transcript of what Jarvis and the user said, and a badge with the vision model's last verdict and what it saw. |
| No spoken output. | The page reads steps, advice, safety notes and warnings aloud (can be switched off). |
| Speech only worked in the terminal. | "Talk instead" records in the browser; the server transcribes it with the same Whisper model. |
| Faster-Whisper could not read a recording file with current PyAV (`metadata_errors` error; the reason for the old monkey-patches). | `audio_narration.decode_recording` decodes with PyAV directly; no patching. Checked with a WebM/Opus recording like a browser makes. |
| A step could only be judged when the table settled. | "Look now" (`PlanPipeline.request_check`) judges the next frame at once. |

Tried in a real browser against the real server with stand-in models and a stand-in camera: plan
loaded, session started, frames drove steps 1 to 3 including a mistake and its fix, a typed and a
recorded question were answered, steps were confirmed by hand, and the task finished. No console errors.

## Generated plans in the loop (branch `loop-task-plans`)

The instruction generator (`jarvis_instructions`) produces a `TaskInstructions` plan in plain
language. The loop could only follow exact build specs, so nothing the user typed could reach it.

| Gap | What was added |
|---|---|
| The loop only understood `BuildSpec`. | `jarvis_loop/plan.py`: `PlanPipeline` takes a `TaskInstructions` and stands where `MonitorPipeline` stands, so the engine, advisors and outputs are unchanged. |
| Nothing compared a step's `expected_result` with the camera. | `GeminiStepJudge` sends one photo and the step to the vision model, which answers done / mistake / in progress / unclear with a confidence, what it sees, the problem and a fix. |
| A model call per frame would be slow and exhaust the API quota. | One look each time the table settles, never closer than `--check-every` seconds. |
| A model can be wrong, and some steps are invisible to a camera. | Low-confidence answers are ignored; the user can type `n` to confirm a step. |
| Safety notes, materials and assumptions in the plan never reached the user. | Read out before step 1 (`intro`). |
| The main model was only told the instruction. | For plan steps it is also told what the camera should see, the common mistakes, and the judge's problem and fix. |
| No way to run it. | `live --plan FILE`, `live --task "..."` (asks the instruction model first), `demo --plan FILE`. |

Checked against the open instruction-generation branch (`box1-2-finish`) by merging it locally:
the two merge without conflicts, the combined test suite has no new failures, the saved-examples
endpoint feeds the loop, and a typed task went through its Ollama backend (a stand-in server),
into a plan, and through the loop to "Task complete".

## Phase 3: main model and microphone (branch `loop-gemini-voice`)

### `jarvis_vision/llm_guidance.py` (main-model feedback)

| Problem | Fix |
|---|---|
| The module could not be imported: `VerificationResult` was used but never imported. | Imported; the module now has tests (`tests/test_llm_guidance.py`). |
| It called OpenAI (`gpt-4o-mini`) through `openai.ChatCompletion`, which no longer exists in the `openai` package, and `openai` was not in `requirements.txt`. The project's main model is Gemini. | Calls Gemini through the client the vision side already uses (`gemini.GeminiRecognizer`): one API key (`GEMINI_API_KEY`), retries and the backup model included. No new dependency. |
| The prompt carried only the first error's type (`wrong_attribute (color)`), not what was wrong or where. | The prompt now has up to three mistakes in words ("expected blue, found green"), what is still to place, the step instruction, and optionally the task name, recent conversation and why the model is being asked. |
| What the user said went into the prompt as-is. | It is trimmed, length-limited, and the prompt tells the model to treat it as data. |
| The command line built the result with `VerificationResult(**dict)`, which fails on the nested fields, and the whole `__main__` block was pasted twice. | `verification_from_dict` reads what `to_dict` / `/api/vision/verify` produce; one `main()`. |
| A slow model could hold the caller for minutes (90 s timeout, 4 retries). | `make_client` uses a 20 s timeout and one retry for conversation. |
| `generate_feedback` returned nothing, so callers had to re-read the file. | Returns the feedback text; still appends to the JSON-lines file (`output_path=None` skips the file). |

The function names and arguments are unchanged (`build_prompt`, `query_llm`, `generate_feedback`,
`audio_feedback_loop`, `FeedbackMode`). `model` now names a Gemini model.

### `jarvis_vision/audio_narration.py` (microphone to text)

| Problem | Fix |
|---|---|
| Silence was transcribed. After each sentence the buffer kept filling with silence and was sent to Whisper every `pause_duration` seconds; Whisper answers silence with invented words. The committed `narration.jsonl` showed it: " You" every 4 to 5 seconds. | Only audio that follows real speech is kept. Silence alone is never sent to Whisper, and Whisper's own voice filter drops non-speech inside a block. |
| When Whisper failed or was not installed, the text `[mock transcription]` was emitted as if the user had said it. | A failed transcription produces nothing and prints a warning. Without the model, `start()` raises a clear error. |
| Importing the module needed `av`, loaded the Whisper model, and replaced `av.open`, `soundfile.open` and `soundfile.SoundFile` for the whole process. | Importing needs numpy only. The model loads on first use. Audio goes to Whisper as an array, so no temporary file, no `av`, no patches. The root `sitecustomize.py` that carried the same patch is removed, and `soundfile` is dropped from `requirements.txt`. |
| Transcribing ran on the capture thread, so anything said meanwhile was lost; chunks flagged as overflowed were thrown away. | Capture and transcription are separate threads; overflowed chunks are kept. |
| A microphone error ended the thread silently and the object still looked active; `start()` marked it active before checking `sounddevice`. | The error is kept in `.error`, a warning is printed, `.active` goes false. |
| Constant background noise never produced a pause, so the buffer grew without limit. | A block is cut at `max_duration` (30 s). |
| The demo waited with `while True: pass`, using a full CPU core. | It sleeps. |
| The pause test was skipped ("mock stream incompatibility"). | Pause detection is a plain function of the chunks (`_feed`) with its own tests, plus an end-to-end test on a fake microphone stream. |

Checked by hand: a synthesized sentence between two stretches of silence came out as one
transcription with the right words; silence and noise alone came out as nothing.

Also removed: `tmp.wav`, `tmp_narration.jsonl`, `Python/jarvis_vision/narration.jsonl` and
`narration_test.jsonl`. They were test output (one of them a real recording's transcript), and
are now ignored by git.

### `jarvis_loop` (using the two modules)

- `model.GeminiAdvisor`: the main model as a loop advisor, built on `llm_guidance`.
- `live --gemini`, `demo --gemini`: use it. `live --mic`: the microphone feeds `on_speech`.
- Speech reaches the engine through a queue emptied on the loop's thread, because the engine is
  not thread-safe and the microphone callback runs on another thread. Spoken words are never read
  as the `q` / `c` commands.

## Phase 2 hardening (PR #14, branch `loop-integration-fixes`)

| Problem | Fix |
|---|---|
| Phase 2 (camera loop) had been merged into `loop-engine` after that branch was merged, so it never reached `main`. | Brought over. |
| Any exception from the detector or verifier stopped the loop. | One `warning` event per failure; the next frame is tried as usual. |
| A build with no steps crashed on start; steps not numbered 1..N were silently skipped. | Rejected when the engine is created. |
| 30 failed camera reads could be used up in a fraction of a millisecond, so a brief hiccup was reported as a lost camera. | Failed reads are 50 ms apart. |
| The camera stayed open after `q` or a failed calibration. | Always released. |
| `live` accepted non-LEGO builds (crash on the first frame) and stacked builds (waits forever). | Non-LEGO is refused; stacked prints a warning. |
| `c` with no snapshot function was sent to JARVIS as speech; a second `start()` announced step 1 again; build files were read in the Windows code page. | Fixed. |

## Known and not fixed here (other owners)

- `jarvis_vision/mistakes.py` is a stub; the real module was never committed, so
  `jarvis_vision/capture.py` cannot be imported (4 failing tests, 7 skipped).
- `jarvis_vision/api.py`: `/api/vision/recognize` fails on Windows because a temporary file is
  reopened while still open (4 failing tests on Windows).
