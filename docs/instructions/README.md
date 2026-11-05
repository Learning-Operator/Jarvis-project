# Box 1 + 2: user input and instruction generation

A user types a task ("help me replace a bike inner tube"). A small LLM (~8B) turns it into
**structured step-by-step instructions**, which become the "initial input" to the main model
(box 5). This folder documents that module: `Python/jarvis_instructions/`.

## Try it (no LLM server needed)

From `Python/`:

```bash
python3 -m jarvis_instructions "wire up an LED" --demo --text     # canned example, readable
python3 -m jarvis_instructions "wire up an LED" --demo            # same, as JSON
python3 -m unittest discover -s tests                             # all tests
```

`--demo` returns a hand-written example, so teammates (especially the main-model side) can
build against real-shaped data before any model is running.

## With a real model

Any server that speaks the OpenAI chat API works: Ollama, LM Studio, llama.cpp, vLLM, or a hosted
service. With [Ollama](https://ollama.com) (check `ollama.com/library` for the exact model tag):

```bash
ollama pull qwen3.5:9b
python3 -m jarvis_instructions "replace a flat bike inner tube" --text
python3 -m jarvis_instructions "..." --model <other-model-tag>     # try another model
```

Settings can also come from environment variables: `JARVIS_LLM_BASE_URL`, `JARVIS_LLM_MODEL`,
`JARVIS_LLM_API_KEY`. **This has not been run against a real model yet.** The HTTP path is
tested against a fake local server only. Expect to adjust things (first run is the real test).

## HTTP endpoint

Add two lines to `Python/server.py` (same pattern as the vision blueprint):

```python
from jarvis_instructions.api import instructions_bp
app.register_blueprint(instructions_bp)
```

`POST /api/instructions/generate` with `{"prompt": "..."}` returns the instructions JSON.
Errors: 400 bad request, 502 model never produced a valid plan, 503 LLM server unreachable.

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

**Short version:** start with **Qwen3.5-9B**, compare it against **Ministral 3 8B**, and decide with
`evaluate.py` (below), not with benchmark articles.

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

- **Ertan / Neil (main model):** consume `TaskInstructions` JSON (or `to_prompt_text()`). Please
  confirm which form you prefer. The examples in `examples/instructions/` are ready to use now.
- **Darsh (vision/verification):** the repo's `BuildSpec` is entity-and-position based, useful when
  a verifier can check exact locations (LEGO, breadboard). `TaskInstructions` is text-level and works
  for any task. Open question: do some tasks need to generate a `BuildSpec` as well? Not needed yet.
- **Frontend:** not built here. A text box that POSTs to `/api/instructions/generate` and shows
  `clarifying_questions` when present is the natural next piece.

## Open questions

1. Which model, and where does it run (see above)?
2. Should the clarification back-and-forth live in the UI, or should box 5 handle it?
3. JSON or plain text into the main model?
4. Should steps be grounded in web search for known procedures (reduces invented steps)?

## Sources (checked Nov 3, 2026)

- Small-model overview: turingpost.com/p/slmslist (Ministral 3 sizes, license, context)
- Gemma 4: en.wikipedia.org/wiki/Gemma_(language_model); codersera.com Gemma 4 vs Qwen 3.5 comparison
- Qwen lineup and sizes: betterclaw.io "Gemma vs Qwen (October 2026)"; en.wikipedia.org/wiki/Qwen
- Llama 3.1 8B cutoff: siliconflow.com "best open source LLMs under 20B" (roundup)
- Gemini 3.8 Flash (the main model): ai.google.dev/gemini-api/docs/models/gemini-3.8-flash
