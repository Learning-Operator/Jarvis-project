"""Follow a plain-language plan (jarvis_instructions.TaskInstructions) with the camera.

A LEGO build spec says exactly which part goes where, so ``MonitorPipeline`` can check it
by measuring. A generated plan ("fold the paper in half") only says what the camera should
*see* when a step is done (``expected_result``). ``PlanPipeline`` therefore shows the photo
and the step to the vision model and asks which of four states it is in:

    done         the expected result is visible          -> the loop moves to the next step
    mistake      something specific is wrong              -> JARVIS says what and how to fix it
    in_progress  nothing wrong, just not finished         -> silence
    unclear      the photo cannot show it                 -> silence

    plan = load_plan("examples/instructions/paper_airplane.json")
    pipeline = PlanPipeline(plan, GeminiStepJudge(), gate=FrameGate())
    engine = LoopEngine(pipeline, advisor, outputs=[...], intro=plan_intro(plan))

It stands where ``MonitorPipeline`` stands, so the engine, advisors and outputs are unchanged.

Each check is one model call, so they are kept rare: only when the table has settled after
something moved (``gate``), and never more often than ``min_interval`` seconds.

This is the model's judgement of one photo, not a measurement. ``PlanPipeline.confirm`` lets
the user move on by hand when the model cannot see that a step is done.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

from jarvis_instructions.models import InstructionFormatError, TaskInstructions
from jarvis_vision.models import BuildSpec, Status, StepSpec, VerificationResult
from jarvis_vision.perception import _strip_fences

STATES = ("done", "mistake", "in_progress", "unclear")
PLAN_DOMAIN = "generic"


@dataclass
class PlanStep(StepSpec):
    """A plan step in the shape the loop expects, keeping what the camera should see."""

    title: str = ""
    expected_result: str = ""
    common_mistakes: List[str] = field(default_factory=list)
    reference: str = ""             # the assembly graph state after this step, when the plan has one


@dataclass
class StepJudgement(VerificationResult):
    """The vision model's view of one step, in the shape the loop expects from the verifier."""

    seen: str = ""                  # what the model says it sees
    problem: Optional[str] = None   # what is wrong (status INCORRECT)
    fix: Optional[str] = None       # the next thing to do about it
    method: str = "model judgement from one photo, not a measurement"
    say: Optional[str] = None       # a fix to speak as is (the board check's hole-level correction)
    correction: Optional[Dict[str, Any]] = None   # {part, pin, seen_at, should_be, say, box, confidence}
    source: Optional[str] = None    # who decided: "board check" or the judge's name
    timings_ms: Dict[str, float] = field(default_factory=dict)
    observed: Dict[str, Dict[str, str]] = field(default_factory=dict)   # board check: item -> end -> hole

    def to_dict(self) -> Dict[str, Any]:
        out = {**super().to_dict(), "seen": self.seen, "problem": self.problem, "fix": self.fix,
               "method": self.method}
        if self.correction:
            out["correction"] = self.correction
        return out


class StepJudge(Protocol):
    def judge(self, frame: Any, plan: TaskInstructions, step: int) -> Dict[str, Any]:
        """{"state": one of STATES, "confidence": 0..1, "seen": str, "problem": str|None, "fix": str|None}"""
        ...


# ------------------------------------------------------------------ the plan

def load_plan(path: str) -> TaskInstructions:
    """Read a TaskInstructions JSON file (what jarvis_instructions prints or its API returns)."""
    return usable(TaskInstructions.from_dict(json.loads(Path(path).read_text(encoding="utf-8"))))


def usable(plan: TaskInstructions) -> TaskInstructions:
    """The plan, or ValueError if it is a request for clarification rather than steps to follow."""
    if plan.needs_clarification or not plan.steps:
        questions = " ".join(plan.clarifying_questions) or "it has no steps"
        raise ValueError(f"the request is too vague to plan. Answer these and ask again: {questions}")
    return plan


def build_from_plan(plan: TaskInstructions) -> BuildSpec:
    """The plan as a BuildSpec the loop can step through (no parts: there is nothing to measure)."""
    build_id = re.sub(r"[^a-z0-9]+", "_", plan.title.lower()).strip("_") or "task"
    steps: List[StepSpec] = [
        PlanStep(index=s.index, instruction=s.instruction, adds=[], title=s.title,
                 expected_result=s.expected_result, common_mistakes=list(s.common_mistakes),
                 reference=s.reference)
        for s in plan.steps
    ]
    return BuildSpec(build_id=build_id, name=plan.title, steps=steps, domain=PLAN_DOMAIN)


def plan_intro(plan: TaskInstructions) -> List[str]:
    """What the user should hear before step 1: the goal, what to get ready, and the hazards."""
    lines = [f"Task: {plan.title}. Goal: {plan.goal}"]
    if plan.materials:
        items = [f"{m.name} ({m.quantity})" if m.quantity else m.name for m in plan.materials]
        lines.append("You will need: " + ", ".join(items) + ".")
    lines += [f"Safety: {note}" for note in plan.safety_notes]
    lines += [f"I am assuming: {a}" for a in plan.assumptions]
    return lines


# ----------------------------------------------------------------- the judge

CROP_NOTE = ("The photo is a top-down crop of a breadboard around what just changed. Every hole is labelled"
             " with its name (rows a-j, columns by number; t+/t-/b+/b- are the power rails); holes circled"
             " in yellow are where the camera thinks the new legs or wire ends are. Use the labels for positions.")


SCENE_CROP_NOTE = ("The image has three panels. Left: the whole workspace now, with a yellow box around the area"
                   " that changed during this step. Middle: that area when the step started. Right: the same area"
                   " now, zoomed in. Compare the middle and right panels to see exactly what was added or moved,"
                   " and use the left panel to judge where it sits relative to everything else. If something is"
                   " in the wrong place, say where it is and where it should be (left, right, up, down as seen"
                   " in the image, and how far).")


def judge_prompt(plan: TaskInstructions, step: int, crop: Any = False) -> str:
    """``crop``: False (the whole frame), True or "board" (the hole-labelled breadboard crop) or
    "scene" (the three-panel picture of what changed, from ``scene.SceneWatcher``)."""
    this = next(s for s in plan.steps if s.index == step)
    done = [f"{s.index}. {s.instruction}" for s in plan.steps if s.index < step]
    nxt = next((s for s in plan.steps if s.index == step + 1), None)
    lines = [
        "You are checking someone's progress on a hands-on task from one photo of their workspace.",
        *([SCENE_CROP_NOTE] if crop == "scene" else [CROP_NOTE] if crop else []),
        f"Task: {plan.title}",
        f"Goal: {plan.goal}",
        "Steps already finished:" if done else "No steps are finished yet.",
        *done,
        f"Current step {step} of {len(plan.steps)}: {this.instruction}",
        f"When this step is done correctly the camera should see: {this.expected_result}",
    ]
    if this.common_mistakes:
        lines.append("Mistakes people often make at this step: " + "; ".join(this.common_mistakes))
    if this.reference:
        lines += ["Exact reference for this step, computed from the build plan (use it to judge positions,"
                  " orientation and which parts are attached or connected; the photo will not show coordinates):",
                  this.reference]
    if nxt:
        lines.append(f"The step after this one: {nxt.instruction}")
    lines += [
        "",
        "Look only at what is visible in the photo. Do not guess at anything hidden or out of frame.",
        "Choose the state of the CURRENT step:",
        '- "done": what the camera should see is clearly visible.',
        '- "mistake": something specific is visibly wrong and must be undone or corrected.',
        '- "in_progress": nothing is wrong, the step is simply not finished or not started.',
        '- "unclear": the photo cannot show it (blurry, blocked by a hand, out of frame, not visible from here).',
        "Not having done the step yet is in_progress, not a mistake.",
        "",
        'Reply with JSON only: {"state": "done" | "mistake" | "in_progress" | "unclear",',
        ' "confidence": 0.0 to 1.0, "seen": "one sentence on what is visible",',
        ' "problem": "what is wrong, or null", "fix": "the single next thing to do to correct it, or null"}',
    ]
    return "\n".join(lines)


def parse_judgement(text: str) -> Dict[str, Any]:
    """The model's reply as a clean verdict. Raises ValueError if it is not usable JSON."""
    try:
        data = json.loads(_strip_fences(text or ""))
    except json.JSONDecodeError as exc:
        raise ValueError(f"the vision model did not return valid JSON ({exc.msg})") from None
    if not isinstance(data, dict):
        raise ValueError("the vision model did not return a JSON object")
    state = str(data.get("state") or "").strip().lower()
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0

    def clean(v: Any) -> Optional[str]:
        return str(v).strip() if v not in (None, "", "null") and str(v).strip() else None

    return {"state": state if state in STATES else "unclear", "confidence": confidence,
            "seen": clean(data.get("seen")) or "", "problem": clean(data.get("problem")),
            "fix": clean(data.get("fix"))}


def encode_frame(frame: Any, max_side: int = 1024) -> Tuple[bytes, str]:
    """(image bytes, mime type) for the model: a camera frame becomes a JPEG no larger than ``max_side``."""
    if isinstance(frame, (bytes, bytearray, memoryview)):
        data = bytes(frame)
        return data, "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
    import cv2

    from jarvis_vision.preprocess import load_image, resize_long_edge

    ok, buffer = cv2.imencode(".jpg", resize_long_edge(load_image(frame), max_side), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("could not encode the frame as a JPEG")
    return buffer.tobytes(), "image/jpeg"


class GeminiStepJudge:
    """Asks the main model (Gemini, or OpenAI when that is the configured provider) whether the
    photo shows the step done. Needs GEMINI_API_KEY or OPENAI_API_KEY."""

    def __init__(self, client: Any = None, model: Optional[str] = None, timeout: float = 30.0,
                 use_crop: bool = False) -> None:
        """``client``: a ``GeminiRecognizer`` or ``OpenAIClient`` (anything with
        ``ask_about_image(image, mime, prompt)``); by default the main model (``providers.make_client``).
        ``use_crop``: when the pipeline has a labelled crop of what changed, judge that instead of
        the whole frame. Raises RuntimeError if there is no API key."""
        if client is None:
            from .providers import make_client
            client = make_client(model, timeout=timeout)
        self.client = client
        self.use_crop = use_crop
        self.name = str(getattr(client, "model", None) or model or "gemini")
        self.last_usage: Dict[str, int] = {}    # tokens of the last call, when the service reports them

    def _ask(self, image: bytes, mime: str, prompt: str) -> str:
        from jarvis_vision.gemini import GeminiRecognizer, build_request, extract_text

        if isinstance(self.client, GeminiRecognizer) or not hasattr(self.client, "ask_about_image"):
            # the same request ask_about_image sends, kept raw to read the token counts
            raw = self.client._post(build_request(image, mime, prompt))
            meta = (raw.get("usageMetadata") or {}) if isinstance(raw, dict) else {}
            self.last_usage = {"input_tokens": int(meta.get("promptTokenCount") or 0),
                               "output_tokens": int(meta.get("candidatesTokenCount") or 0)}
            return extract_text(raw)
        text = self.client.ask_about_image(image, mime, prompt)
        self.last_usage = dict(getattr(self.client, "last_usage", None) or {})
        return text

    def judge(self, frame: Any, plan: TaskInstructions, step: int, crop: Any = False) -> Dict[str, Any]:
        """``crop``: the frame is a crop of what changed, not the whole workspace (see ``judge_prompt``)."""
        image, mime = encode_frame(frame)
        return parse_judgement(self._ask(image, mime, judge_prompt(plan, step, crop)))


# -------------------------------------------------------------- the pipeline

class PlanPipeline:
    """Stands in for ``MonitorPipeline`` when the task is a TaskInstructions plan.

    ``gate``: optional ``preprocess.FrameGate``. With it, a frame is judged once each time the
    table settles; give the gate here, not to the engine, so a settled frame that arrives
    inside ``min_interval`` is judged as soon as the interval is over instead of being lost.
    Without a gate every frame is a candidate, limited only by ``min_interval``.

    ``min_confidence``: judgements the model is less sure of than this are treated as unclear.

    ``fast``: optional ``fastcheck.FastChecker`` (breadboard plans with a mapped board). On every
    settle it compares the board with the last look and the step's planned holes in a few ms. A
    confident verdict is published at once, with a spoken ``say`` for mistakes; a change it cannot
    explain goes to the model judge as before (on the labelled crop when the judge has ``use_crop``).
    When nothing changed on the board, the model is not asked. ``min_interval`` limits model calls only.
    ``fast`` may also be a ``scene.SceneWatcher`` (any task, no board): it never decides, but the model
    is asked only when the view changed, always sees the three-panel picture of what changed, and a
    mistake carries ``correction.box`` (where on the frame the change is).

    ``runner``: optional ``background.JudgeRunner``. With it, model calls never block ``process``:
    the job runs on a worker and its answer comes back through ``LoopEngine.on_judgement`` (which
    calls ``accept``). The model then also checks the board check's verdicts after the fact
    (``confirm_with_model``) and can overrule a fast "mistake" when it is at least
    ``overrule_confidence`` sure the step is done.
    """

    def __init__(self, plan: TaskInstructions, judge: StepJudge, gate: Any = None,
                 min_interval: float = 4.0, min_confidence: float = 0.6, start_step: int = 1,
                 fast: Any = None, runner: Any = None, confirm_with_model: bool = True,
                 overrule_confidence: float = 0.8, clock: Any = time.perf_counter) -> None:
        self.plan = usable(plan)
        self.build = build_from_plan(plan)
        self.judge = judge
        self.gate = gate
        self.min_interval = min_interval
        self.min_confidence = min_confidence
        self.step = start_step
        self.finished = False
        self.fast = fast
        self.runner = runner
        self.confirm_with_model = confirm_with_model
        self.overrule_confidence = overrule_confidence
        self.clock = clock
        self.last_judgement: Optional[StepJudgement] = None  # the latest one, including unclear ones
        self.last_fast: Any = None                  # the board check's latest outcome
        self.last_confirmation: Optional[Dict[str, Any]] = None   # the model's view of the last fast verdict
        self._wanted = gate is None     # a settled frame is waiting to be judged
        self._last_check: Optional[float] = None
        self._last_status: Optional[Status] = None
        self._last_problem: Optional[str] = None
        self._forced = False
        self._settle_id = 0
        self._last_fast_settle = -1     # settle of the latest published fast verdict
        self._pending = False           # a "judge" job is out
        self._confirm_pending = False
        self._look_box: Optional[List[int]] = None   # where the change was when the model was last asked
        self._held: Tuple[Any, Any] = (None, None)    # (crop, box) of the settle still waiting for a look
        self.checks = 0                 # how many times the judge has been asked
        self.fast_checks = 0            # how many board checks gave a verdict

    def request_check(self) -> None:
        """Judge the next frame whatever the gate and the interval say (the user asked JARVIS to look)."""
        self._forced = True

    def process(self, frame: Any, timestamp: float) -> Optional[StepJudgement]:
        """Judge the frame if it is time to. Returns a judgement only when there is news:
        the step is done, a mistake is seen, or the state changed."""
        if self.finished:
            return None
        settled = False
        if self.gate is not None:
            if self.gate.update(frame):
                self._wanted = settled = True
            elif self.gate.last_motion > self.gate.motion_threshold:
                self._wanted = False    # things are moving again: wait for the next settle
                self._held = (None, None)
        started = self.clock()
        crop, fast_timings, box = None, {}, None
        if self.fast is not None and (settled or self._forced or self.gate is None):
            self._settle_id += 1
            out = self.fast.check(frame, self.step, self.clock)
            self.last_fast, fast_timings = out, dict(out.timings_ms)
            if out.decision is not None and out.confidence >= self.min_confidence:
                self._forced = False
                self._wanted = self.gate is None
                self.fast_checks += 1
                self._last_fast_settle = self._settle_id
                step = self.step
                published = self._publish(self._fast_result(out, timestamp, started))
                if published is not None and out.decision in ("mistake", "done"):
                    self._confirm(frame, out, step, timestamp, started, published.status)
                return published
            if out.nothing_changed and not self._forced:
                self._wanted = self.gate is None
                return None
            if out.change is not None:
                crop = out.change.crop
                box = getattr(out.change, "box", None)
            self._held = (crop, box)
        elif self._wanted:
            crop, box = self._held      # a settle that waited out min_interval keeps what it found
        if not self._forced:
            if not self._wanted:
                return None
            if self._last_check is not None and timestamp - self._last_check < self.min_interval:
                return None
            if self._pending:
                return None             # the model is still looking at an earlier settle
        self._forced = False
        self._wanted = self.gate is None
        self._last_check = timestamp
        self.checks += 1
        self._look_box = box if crop is not None else None
        self._held = (None, None)
        look = self._look(frame, crop, self.step)
        if self.runner is not None:
            from .background import Job

            self._pending = True
            self.runner.submit(Job("judge", self.step, self._settle_id, timestamp, started, look))
            return None
        t0 = self.clock()
        result = self._to_result(look(), timestamp)
        result.timings_ms = {**fast_timings, "model": _ms(self.clock() - t0)}
        return self._publish(result)

    def _look(self, frame: Any, crop: Any, step: int) -> Any:
        """The model call to make, as a function of nothing (so it can run on another thread)."""
        judge, plan = self.judge, self.plan
        kind = getattr(self.fast, "crop_kind", "board")
        if crop is not None and kind == "scene" and _takes_crop(judge):
            return lambda: judge.judge(crop, plan, step, crop="scene")   # it includes the whole view
        if crop is not None and getattr(judge, "use_crop", False):
            return lambda: judge.judge(crop, plan, step, crop=True)
        return lambda: judge.judge(frame, plan, step)

    def _confirm(self, frame: Any, out: Any, step: int, timestamp: float, started: float, status: Status) -> None:
        """Let the model check a board-check verdict after it was already spoken (background only)."""
        if self.runner is None or not self.confirm_with_model or self._confirm_pending:
            return
        from .background import Job

        crop = out.change.crop if out.change is not None else None
        self._confirm_pending = True
        self.runner.submit(Job("confirm", step, self._settle_id, timestamp, started,
                               self._look(frame, crop, step), fast_status=status.value))

    def accept(self, job: Any, verdict: Optional[Dict[str, Any]], timestamp: float) -> Optional[StepJudgement]:
        """A model answer that ran in the background. Returns a judgement when it is news."""
        if job.kind == "judge":
            self._pending = False
        else:
            self._confirm_pending = False
        if verdict is None:
            return None
        if job.kind == "confirm":
            agrees = {"incorrect": "mistake", "correct": "done"}.get(job.fast_status) == verdict.get("state")
            self.last_confirmation = {"step": job.step, "fast": job.fast_status, "model": verdict.get("state"),
                                      "confidence": verdict.get("confidence"), "agrees": agrees,
                                      "seen": verdict.get("seen"), "model_ms": job.model_ms}
            overrule = (job.fast_status == Status.INCORRECT.value and verdict.get("state") == "done"
                        and float(verdict.get("confidence") or 0) >= self.overrule_confidence)
            if not overrule or self.finished or job.step != self.step:
                return None
            result = self._to_result(verdict, timestamp)
            result.method = "model overruled the board check"
        else:
            if self.finished or job.step != self.step or job.settle_id < self._last_fast_settle:
                return None             # stale: the step moved on, or the board check answered a later settle
            result = self._to_result(verdict, timestamp)
        result.timings_ms = {"model": job.model_ms, "settle_to_answer": _ms(self.clock() - job.settled_at)}
        return self._publish(result)

    def confirm(self, timestamp: float) -> Optional[StepJudgement]:
        """The user says the step is done: move on without asking the model."""
        if self.finished:
            return None
        return self._publish(StepJudgement(
            build_id=self.build.build_id, step=self.step, status=Status.CORRECT, confidence=1.0,
            timestamp=timestamp, domain=PLAN_DOMAIN, seen="You said this step is done.", method="confirmed by the user"))

    def _fast_result(self, out: Any, timestamp: float, started: float) -> StepJudgement:
        status = {"done": Status.CORRECT, "mistake": Status.INCORRECT}.get(out.decision, Status.IN_PROGRESS)
        correction = out.correction if status == Status.INCORRECT else None
        say = correction["say"] if correction else None
        result = StepJudgement(
            build_id=self.build.build_id, step=self.step, status=status, confidence=out.confidence,
            timestamp=timestamp, domain=PLAN_DOMAIN, seen=out.seen or out.reason,
            problem=out.problem if correction else None, fix=say,
            method="board check: changed holes compared with the plan's nets", say=say,
            correction=correction, source="board check", observed=dict(out.observed))
        result.timings_ms = {**out.timings_ms, "settle_to_verdict": _ms(self.clock() - started)}
        return result

    def _to_result(self, verdict: Dict[str, Any], timestamp: float) -> StepJudgement:
        state, confidence = verdict.get("state"), float(verdict.get("confidence") or 0.0)
        status = {"done": Status.CORRECT, "mistake": Status.INCORRECT,
                  "in_progress": Status.IN_PROGRESS}.get(state, Status.UNCERTAIN)
        reason = None
        if status == Status.UNCERTAIN:
            reason = "cannot_tell_from_the_photo"
        elif status != Status.IN_PROGRESS and confidence < self.min_confidence:
            status, reason = Status.UNCERTAIN, "low_confidence_judgement"
        result = StepJudgement(
            build_id=self.build.build_id, step=self.step, status=status, confidence=confidence,
            timestamp=timestamp, reason=reason, domain=PLAN_DOMAIN, seen=verdict.get("seen") or "",
            problem=verdict.get("problem") if status == Status.INCORRECT else None,
            fix=verdict.get("fix") if status == Status.INCORRECT else None,
            source=str(getattr(self.judge, "name", "") or "") or None)
        if status == Status.INCORRECT and self._look_box is not None:
            say = " ".join(t.rstrip(".") + "." for t in (result.problem, result.fix) if t) or None
            result.correction = {"part": None, "pin": None, "seen_at": None, "should_be": None, "say": say,
                                 "box": list(self._look_box), "confidence": confidence}
        return result

    def _publish(self, result: StepJudgement) -> Optional[StepJudgement]:
        self.last_judgement = result
        if result.status == Status.UNCERTAIN:
            return None
        # Plain progress is reported once. A mistake seen again after the table settled is news
        # (the user changed something and it is still wrong); without a gate, only a different one is.
        if result.status == self._last_status:
            repeat_is_news = self.gate is not None or result.problem != self._last_problem
            if result.status != Status.INCORRECT or not repeat_is_news:
                return None
        self._last_status, self._last_problem = result.status, result.problem
        if result.status == Status.CORRECT:
            self._last_status = None
            if self.fast is not None:
                self.fast.step_done(result.step, result.observed)
            if self.step >= len(self.build.steps):
                self.finished = True
            else:
                self.step += 1
        return result


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def _takes_crop(judge: Any) -> bool:
    """Whether ``judge.judge`` accepts ``crop=`` (the StepJudge protocol does not require it)."""
    import inspect

    try:
        params = inspect.signature(judge.judge).parameters
    except (TypeError, ValueError, AttributeError):
        return False
    return "crop" in params or any(p.kind == p.VAR_KEYWORD for p in params.values())


class ScriptedJudge:
    """For demos and tests: each 'frame' already is the verdict."""

    name = "scripted"

    def judge(self, frame: Any, plan: TaskInstructions, step: int, crop: bool = False) -> Dict[str, Any]:
        return dict(frame)


__all__ = [
    "PlanPipeline", "PlanStep", "StepJudgement", "StepJudge", "GeminiStepJudge", "ScriptedJudge",
    "load_plan", "usable", "build_from_plan", "plan_intro", "judge_prompt", "parse_judgement",
    "encode_frame", "InstructionFormatError",
]
