# Box 1 + 2: user input and instruction generation

A user types a task ("help me replace a bike inner tube"). A small LLM (**Qwen3.5**, ~8B class)
turns it into **structured step-by-step instructions as JSON**, which become the "initial input"
to the main model (box 5). Box 1 is the web page (`frontend/src/TaskPlanner.jsx`); box 2 is
`Python/jarvis_instructions/`.

```
typed task -> TaskPlanner page -> POST /api/instructions/generate -> Qwen3.5 (via Ollama)
           -> validated TaskInstructions JSON -> shown on the page + handed to the main model
```

## Try it without any model

From `Python/` (with the virtual environment active):

```bash
python3 -m jarvis_instructions "wire up an LED" --demo --text     # canned example, readable
python3 -m unittest discover -s tests                             # all tests
```

`--demo` returns a hand-written example, so everyone can build against real-shaped data.

## Run the whole thing with the real model (WSL / Linux)

**1. Install Ollama inside WSL** (not Windows; a Windows install is hard to reach from WSL):

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama --version
```

If the installer asks for `zstd`: `sudo apt install zstd`, then rerun it.
If later steps say Ollama is not running, start it in its own terminal: `ollama serve`.

**2. Pull the model** (a multi-gigabyte download; use good Wi-Fi):

```bash
ollama pull qwen3.5:9b
```

No GPU, or it is too slow? Run `nvidia-smi` to see whether WSL can see one. Without a GPU, use a
smaller model: `ollama pull qwen3.5:4b` (check `ollama.com/library/qwen3.5` for exact tags), then
set `JARVIS_LLM_MODEL=qwen3.5:4b`.

**3. Configure.** Create a file named `.env` in the repo root (it is gitignored; never commit it):

```
BRICKSET_API_KEY=unused
JARVIS_LLM_MODEL=qwen3.5:9b
```

`BRICKSET_API_KEY=unused` is a placeholder the existing LEGO loader insists on.

**4. Check it works** (run this before any demo):

```bash
cd Python
python3 -m jarvis_instructions --check
```

It says whether the server is reachable, whether the model is installed, and how long one real
plan takes, with a fix for each failure. Over about a minute, switch to a smaller model.

**5. Ask for a plan:**

```bash
python3 -m jarvis_instructions "help me replace a flat bike inner tube" --text
```

**6. Run the web app** in two more terminals:

```bash
# terminal A
cd Python && python3 server.py
# terminal B (needs Node 20.19+; if `node --version` fails: sudo apt install nodejs npm)
cd frontend && npm install && npm run dev
```

Open http://localhost:5173. The planner is at the top. The status line shows whether the model is
ready. The **saved example** buttons load plans instantly with no model, which is your safety net
for a live demo.

## Settings

All optional; set in `.env` or the environment.

| Variable | Default | Meaning |
|---|---|---|
| `JARVIS_LLM_BACKEND` | `ollama` | `ollama`, or `openai` for LM Studio, vLLM, a hosted service |
| `JARVIS_LLM_MODEL` | `qwen3.5:9b` | model name on the server |
| `JARVIS_LLM_BASE_URL` | `http://localhost:11434` | where the server is |
| `JARVIS_LLM_TIMEOUT` | `300` | seconds to wait for one reply |
| `JARVIS_LLM_NUM_CTX` | `8192` | Ollama context window (tokens) |
| `JARVIS_LLM_API_KEY` | empty | only for hosted `openai`-style services |

Reasoning ("thinking") is switched **off** for Ollama requests, since it makes JSON generation
much slower. Models without that switch are retried without it automatically.

## HTTP endpoints

Registered in `Python/server.py` (`app.register_blueprint(instructions_bp)`).

- `POST /api/instructions/generate` with `{"prompt": "..."}` returns the instructions JSON.
  Errors: 400 bad request, 502 the model never produced a valid plan, 503 server unreachable.
- `GET /api/instructions/status`: is the model ready?
- `GET /api/instructions/examples` and `/examples/<id>`: saved plans, no model needed.

## If something goes wrong

- **"could not reach Ollama":** it is not running (`ollama serve`) or this is not the WSL terminal it was installed in.
- **"model is not installed":** run the `ollama pull ...` line it prints.
- **Killed or crashes while loading the model:** WSL may be limiting memory. Create
  `C:\Users\<you>\.wslconfig` containing `[wsl2]` and `memory=12GB`, then run `wsl --shutdown`
  in Windows and reopen the terminal.
- **Slow:** smaller model, or lower `JARVIS_LLM_NUM_CTX`.
- **Invalid output after retries (502):** run the evaluate script (below) and read the failures.

## Testing

```bash
cd Python && python3 -m unittest tests.test_instructions      # backend, API, preflight
node --test frontend/src/planner.test.js                       # frontend logic, no install needed
```

**Honest status:** all of the above is tested against fake servers that imitate Ollama's API. It
has **not** been run against a real Qwen3.5 model or in a real browser by the author. The
preflight command and the example buttons exist because the first real run is where surprises
show up.

## The format (what box 5 receives)

Schema: `Python/schemas/task_instructions.schema.json`. Examples: `Python/examples/instructions/`.

```
title, goal                    what the task is and what "done" looks like
needs_clarification            true when the request was too vague / not a hands-on task
clarifying_questions[]         1-3 questions for the user (only then)
assumptions[]                  things the generator guessed (sizes, models, quantities)
materials[]  {name, kind, quantity}      kind = "material" | "tool"
safety_notes[]
steps[]      {index, title, instruction, expected_result, materials_used[], common_mistakes[]}
meta                           added by code: user prompt, model, timestamp, attempts
```

Design choices worth knowing:

- **`expected_result` is the key field.** It says what a camera should *see* when the step is done.
  That is what the main model compares against live video. It is required on every step.
- **Task-agnostic on purpose.** The team widened from LEGO to anything on camera, and a small LLM
  cannot produce exact coordinates for arbitrary tasks. Steps are plain language.
- **Vague requests get questions, not made-up plans.** "Help me build something" returns
  `needs_clarification: true`.
- **Code, not the LLM, owns bookkeeping.** Step numbers are renumbered by position and `meta` is
  added after generation, since small models get these wrong and they carry no information.
- **Bad output is retried.** Each reply is parsed and validated. On failure the model is shown its
  own error and asked again (default 2 retries). `to_prompt_text()` renders a compact plain-text
  version if the main model prefers text over JSON.

## Choosing the ~8B model

**Decision (team): Qwen3.5.** The 9B is the default; the 4B is the fallback for machines without a GPU.
If output quality disappoints, compare against **Ministral 3 8B** with `evaluate.py` (below).

| Model | Size | Notes (from sources listed at the bottom; I have not run any of them) |
|---|---|---|
| Qwen3.5 (small) | 0.8B, 2B, 4B, **9B** | Released Feb-Mar 2026, Apache 2.0, 262K context, natively multimodal. Reported ~6-8 GB at 4-bit for the 9B. Has no true 8B size. |
| Ministral 3 | 3B, **8B**, 14B | Apache 2.0, 256K context, text + images, aimed at edge/local use. The one literal 8B. |
| Gemma 4 | E2B, E4B, 12B, 26B-A4B, 31B | Released April 2026 (12B added June 3). Handles images and audio on small sizes. **License is reported inconsistently** (Apache 2.0 on Wikipedia, "Gemma Terms of Use" in another source); check before relying on it. 12B is above the "~8B" target. |
| Qwen3-8B, Llama 3.1 8B | 8B | Older but widely supported. Llama 3.1's knowledge cutoff is Dec 2023. Fallback if a newer model is awkward to run. |

Why not just trust the rankings: every "best small LLM" roundup I found measures general benchmarks
(chat, coding, reasoning), and the ones from search results looked like SEO articles. None measures
*this* task: writing safe, ordered, camera-checkable steps for a physical job. Also, a hard schema
constraint (the `response_format` we send) makes valid JSON largely a solved problem for any of
these models, so the differences that matter are **step quality, sensible `expected_result`s,
honesty about assumptions, and speed on your hardware**.

Things to decide with the team:

- **Where does it run?** A 9B model at 4-bit wants roughly 6-8 GB of GPU/unified memory. If club
  laptops cannot do that, point `JARVIS_LLM_BASE_URL` at a hosted server running the same open
  model. No code changes.
- **Thinking mode.** Qwen3.5 and Gemma 4 ship reasoning variants. For plain JSON generation you
  probably want it off for speed; `<think>` blocks are stripped from replies either way.
- **Honest limits.** An 8B model will sometimes write plausible but wrong procedures, especially
  for product-specific or dangerous tasks (the prompt tells it to avoid inventing details and to
  list assumptions). The main model sees the real workspace and can catch errors, and `safety_notes`
  are a first line of defense. Grounding steps in web search is a possible later upgrade.

### Run the comparison

```bash
cd Python
python3 -m jarvis_instructions.evaluate --model qwen3.5:9b --out results/qwen
python3 -m jarvis_instructions.evaluate --model <ministral-tag> --out results/ministral
```

It sends 12 prompts (`examples/instructions/eval_prompts.jsonl`: bike tire, LED, soldering, light
switch, a LEGO build, plus 3 vague/off-topic ones that should trigger clarifying questions) and
reports: valid output rate, valid-on-first-try rate, plan-vs-clarify correctness, average steps,
average seconds. **It cannot judge whether the steps are good.** Open the saved plans in `--out`
and read a few side by side; that is what picks the winner. Add prompts the real use case needs.

## How this connects to the rest of the pipeline

- **Ertan / Neil (main model):** consume `TaskInstructions` **as JSON** (decided). `to_prompt_text()`
  is available if plain text is ever wanted. The page's "JSON handed to the main model" panel shows
  exactly what is passed, and `examples/instructions/` has ready samples.
- **Darsh (vision/verification):** the repo's `BuildSpec` is entity-and-position based, useful when
  a verifier can check exact locations (LEGO, breadboard). `TaskInstructions` is text-level and works
  for any task. Open question: do some tasks need to generate a `BuildSpec` as well? Not needed yet.
- **Frontend:** `TaskPlanner.jsx` is the text box. It shows the plan, or the clarifying questions,
  and calls `onPlan(plan)` so another component can take the result.

## Open questions

1. Wiring the plan into the live loop: `jarvis_loop` only understands `BuildSpec` today, so the main
   model's advisor needs a version that takes `TaskInstructions` and compares `expected_result`
   against what the camera sees.
2. Should steps be grounded in web search for known procedures (reduces invented steps)?
3. Streaming the model's output to the page so long plans show progress.

## Sources (checked Nov 3, 2026)

- Small-model overview: turingpost.com/p/slmslist (Ministral 3 sizes, license, context)
- Gemma 4: en.wikipedia.org/wiki/Gemma_(language_model); codersera.com Gemma 4 vs Qwen 3.5 comparison
- Qwen lineup and sizes: betterclaw.io "Gemma vs Qwen (October 2026)"; en.wikipedia.org/wiki/Qwen
- Llama 3.1 8B cutoff: siliconflow.com "best open source LLMs under 20B" (roundup)
- Gemini 3.8 Flash (the main model): ai.google.dev/gemini-api/docs/models/gemini-3.8-flash
