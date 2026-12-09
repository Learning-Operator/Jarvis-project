"""The live loop: turns frames, speech and the passage of time into events for the user.

    engine = LoopEngine(MonitorPipeline(detector, build), advisor, outputs=[ConsoleOutput()])
    engine.start(t)
    engine.on_frame(frame, t)     # every camera frame
    engine.on_speech(text, t)     # every transcript
    engine.tick(t)                # now and then, for idle hints
    engine.confirm_step(t)        # the user says the step is done (pipelines that allow it)

``pipeline`` is a ``MonitorPipeline`` (exact builds) or a ``plan.PlanPipeline`` (plain-language plans).

Vision decides; the engine only decides *when to speak*:
  * a step is announced when it starts, and the build when it is finished;
  * a mistake gets advice, and so does fixing it;
  * the user speaking always gets an answer;
  * after ``idle_after`` seconds with no progress, a hint.
The pipeline already smooths frames and reports only state changes, so the model
is called a handful of times per step, not per frame.

Every call returns the events it produced and also sends them to ``outputs``.
Time is passed in, so the engine is deterministic and needs no threads.
"""
from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from jarvis_vision.models import Status, StepSpec, VerificationResult
from jarvis_vision.pipeline import MonitorPipeline

from .advice import AdviceRequest, Advisor, fallback_advice

Output = Callable[["LoopEvent"], None]


@dataclass
class LoopEvent:
    kind: str                       # "note" | "step" | "status" | "advice" | "user" | "finished" | "warning"
    t: float                        # session time, seconds
    step: int
    text: str = ""
    status: Optional[str] = None    # verifier status, for "status" events
    trigger: Optional[str] = None   # what caused advice: "vision" | "speech" | "idle"
    source: Optional[str] = None    # who wrote the text: "rules", an advisor name, or "fallback"
    detail: Optional[str] = None    # why the fallback was used
    timings_ms: Dict[str, float] = field(default_factory=dict)
    correction: Optional[Dict[str, Any]] = None   # vision advice: {part, pin, seen_at, should_be, say, box, confidence}

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in (None, "", {})}


class LoopEngine:
    def __init__(
        self,
        pipeline: MonitorPipeline,
        advisor: Optional[Advisor] = None,
        outputs: Iterable[Output] = (),
        gate: Any = None,
        idle_after: float = 30.0,
        history_size: int = 6,
        clock: Callable[[], float] = time.perf_counter,
        intro: Sequence[str] = (),
        finished_text: str = "Build complete. Nice work!",
    ) -> None:
        """``gate``: optional object with ``update(frame) -> bool`` (e.g. preprocess.FrameGate);
        frames it rejects never reach the detector.
        ``intro``: lines said once at the start, before step 1 (goal, materials, safety notes)."""
        indexes = [s.index for s in pipeline.build.steps]
        if not indexes or indexes != list(range(1, len(indexes) + 1)):
            raise ValueError(f"build steps must be numbered 1 to N in order, got {indexes}")
        self.pipeline = pipeline
        self.build = pipeline.build
        self.advisor = advisor
        self.outputs = list(outputs)
        self.gate = gate
        self.idle_after = idle_after
        self.clock = clock
        self.intro = [line for line in intro if line]
        self.finished_text = finished_text
        self.history: Deque[Tuple[str, str]] = deque(maxlen=history_size)
        self.last_result: Optional[VerificationResult] = None
        self._last_activity = 0.0
        self._started = False
        self._spoken_mistake = None
        self._vision_error: Optional[str] = None  # the failure already reported, until vision works again

    @property
    def finished(self) -> bool:
        return self.pipeline.finished

    @property
    def step(self) -> StepSpec:
        return next(s for s in self.build.steps if s.index == self.pipeline.step)

    # ------------------------------------------------------------------ inputs

    def start(self, t: float) -> List[LoopEvent]:
        if self._started:
            return []
        self._started = True
        notes = [LoopEvent("note", t, self.pipeline.step, line, source="rules") for line in self.intro]
        return self._emit(notes + [self._step_event(t)], t)

    def on_frame(self, frame: Any, t: float) -> List[LoopEvent]:
        if not self._started or self.finished:
            return []
        if self.gate is not None and not self.gate.update(frame):
            return []
        t0 = self.clock()
        try:
            result = self.pipeline.process(frame, t)
        except Exception as exc:  # a detector that fails (bad frame, network) must not stop the loop
            return self._vision_failed(exc, t)
        vision_ms = _ms(self.clock() - t0)
        if result is None:
            return []
        self._vision_error = None
        return self._on_result(result, t, {"vision": vision_ms}, started=t0)

    def on_judgement(self, job: Any, verdict: Optional[Dict[str, Any]], error: Optional[BaseException],
                     t: float) -> List[LoopEvent]:
        """A model answer that ran in the background (``background.JudgeRunner``). Call it from the
        engine's thread, or under the same lock as every other engine call."""
        accept = getattr(self.pipeline, "accept", None)
        if not self._started or accept is None:
            return []
        if error is not None:
            accept(job, None, t)
            return self._vision_failed(error, t)
        self._vision_error = None
        result = accept(job, verdict, t)
        if result is not None:
            return self._on_result(result, t, {"model": job.model_ms}, started=job.settled_at)
        if job.kind == "confirm" and verdict is not None:   # for the log: did the model agree?
            seen = getattr(self.pipeline, "last_confirmation", None) or {}
            event = LoopEvent("status", t, job.step, status=str(verdict.get("state")), source="model check",
                              detail=f"model {'agrees with' if seen.get('agrees') else 'disagrees with'} "
                                     f"the board check ({job.fast_status})",
                              timings_ms={"model": job.model_ms, "settle_to_event": _ms(self.clock() - job.settled_at)})
            return self._emit([event], t)
        return []

    def confirm_step(self, t: float) -> List[LoopEvent]:
        """The user says the current step is done. Only pipelines with ``confirm`` allow it
        (a plan judged by a model can be overruled; a measured build cannot)."""
        confirm = getattr(self.pipeline, "confirm", None)
        if not self._started or self.finished or confirm is None:
            return []
        result = confirm(t)
        return self._on_result(result, t, {}) if result is not None else []

    def _on_result(self, result: VerificationResult, t: float, timings: Dict[str, float],
                   started: Optional[float] = None) -> List[LoopEvent]:
        timings = {**getattr(result, "timings_ms", {}), **timings}
        events = [LoopEvent("status", t, result.step, status=result.status.value, timings_ms=timings,
                            source=getattr(result, "source", None))]
        previous, self.last_result = self.last_result, result
        if result.status == Status.CORRECT:
            self.last_result = None
            if getattr(self.pipeline,"pending_completion",None) is not None:
                next_step = next((step for step in self.build.steps if step.index == result.step+1),None)
                fallback = ("That looks complete. " + (getattr(next_step,"spoken_instruction","") or next_step.instruction)
                            if next_step else "That looks complete. You're all set.")
                if result.method == "confirmed by the user":
                    fallback = fallback.replace("That looks complete.","All right.")
                text = getattr(result,"transition_speech",None) or fallback
                self.pipeline.pending_speech = text
                # This is only a candidate announcement. Publish the next instruction after commit.
                # Otherwise every interrupted confirmation appears as a repeated next step in history.
            elif self.finished:
                events.append(LoopEvent("finished", t, result.step, self.finished_text, source="rules"))
            else:
                events.append(self._step_event(t))
        elif result.status == Status.INCORRECT:
            signature = (result.step, getattr(result, "problem", None),
                         getattr(result, "fix", None), str(getattr(result, "errors", [])))
            # Keep the visual warning, but speak only clear new mistakes. Do not
            # repeat the same correction each time the user's hands settle.
            if (result.confidence >= 0.8 or str(getattr(result,"method","")).startswith("board check:")) and signature != self._spoken_mistake:
                events.append(self._vision_mistake(result, t))
                self._spoken_mistake = signature
        elif previous is not None and previous.status == Status.INCORRECT:
            events.append(self._advice(t, "vision"))  # the mistake was fixed
        if result.status in (Status.CORRECT, Status.IN_PROGRESS):
            self._spoken_mistake = None
        if started is not None and hasattr(result, "timings_ms"):  # plan steps: from the settled frame
            for event in events:
                event.timings_ms = {**timings, **event.timings_ms, "settle_to_event": _ms(self.clock() - started)}
        return self._emit(events, t)

    def _vision_mistake(self, result: VerificationResult, t: float) -> LoopEvent:
        """A mistake that already carries its fix (the board check's ``say``, or the judge's ``fix``)
        is spoken as is: no advisor call, so it is heard as soon as it is seen. Otherwise the advisor
        words it as before."""
        say, fix = getattr(result, "say", None), getattr(result, "fix", None)
        if not (say or fix):
            return self._advice(t, "vision")
        request = AdviceRequest(self.build, self.step, "vision", result, "", tuple(self.history))
        from jarvis_audio.spoken import speakable
        text = speakable(say or " ".join(t.rstrip(".")+"." for t in (getattr(result,"problem",None),fix) if t) or fallback_advice(request))[:500]
        event = LoopEvent("advice", t, self.pipeline.step, text, trigger="vision",
                          source=getattr(result, "source", None) or "rules",
                          correction=getattr(result, "correction", None))
        self.history.append(("jarvis", event.text))
        return event

    def finish_transition(self,t):
        advance = getattr(self.pipeline,"advance_pending",None)
        if advance is None or advance(t) is None:return []
        if self.finished:
            event = LoopEvent("finished",t,self.pipeline.step,self.finished_text,source="announced transition")
        else:
            event = self._step_event(t)
            event.source = "announced transition"
        return self._emit([event],t)

    def on_speech(self, text: str, t: float) -> List[LoopEvent]:
        text = text.strip()
        if not self._started or not text:
            return []
        events = [LoopEvent("user", t, self.pipeline.step, text)]
        self.history.append(("user", text))
        if self.finished:
            events.append(LoopEvent("advice", t, self.pipeline.step, "The build is already complete.",
                                    trigger="speech", source="rules"))
        else:
            events.append(self._advice(t, "speech", text))
        return self._emit(events, t)

    def on_camera_lost(self, t: float) -> List[LoopEvent]:
        if not self._started:
            return []
        return self._emit([LoopEvent("warning", t, self.pipeline.step,
                                     "I lost the camera feed. Check the camera connection.", source="rules")], t)

    def tick(self, t: float) -> List[LoopEvent]:
        if (not self._started or self.finished or getattr(self.pipeline,"pending_completion",None) is not None
                or self._vision_error is not None
                or (self.last_result is not None and self.last_result.status == Status.UNCERTAIN)
                or getattr(getattr(self.pipeline, "last_judgement", None), "status", None) == Status.UNCERTAIN
                or t - self._last_activity < self.idle_after):
            return []
        return self._emit([self._advice(t, "idle")], t)

    # ----------------------------------------------------------------- helpers

    def _vision_failed(self, exc: Exception, t: float) -> List[LoopEvent]:
        """Warn once per failure, not once per frame; the next frame is tried as usual."""
        detail = f"{type(exc).__name__}: {exc}"
        if self._vision_error is not None:
            return []
        self._vision_error = detail
        return self._emit([LoopEvent("warning", t, self.pipeline.step, "Visual checks are temporarily unavailable. Retrying automatically.",
                                     source="vision unavailable", detail=detail)], t)

    def _step_event(self, t: float) -> LoopEvent:
        step = self.step
        from jarvis_vision.part_facts import reviewed_step_speech
        instruction = reviewed_step_speech(step)
        return LoopEvent("step", t, step.index, f"Step {step.index} of {len(self.build.steps)}: " + instruction,
                         source="rules")

    def _advice(self, t: float, trigger: str, narration: str = "") -> LoopEvent:
        request = AdviceRequest(self.build, self.step, trigger, self.last_result, narration, tuple(self.history))
        event = LoopEvent("advice", t, self.pipeline.step, trigger=trigger)
        if self.advisor is None:
            event.text, event.source = fallback_advice(request), "rules"
        else:
            t0 = self.clock()
            try:
                event.text, event.source = self.advisor.advise(request).strip(), self.advisor.name
                if not event.text:
                    raise ValueError("advisor returned no text")
            except Exception as exc:  # the loop must keep running whatever the model does
                event.text, event.source, event.detail = fallback_advice(request), "fallback", str(exc)
            event.timings_ms["advice"] = _ms(self.clock() - t0)
        self.history.append(("jarvis", event.text))
        return event

    def _emit(self, events: List[LoopEvent], t: float) -> List[LoopEvent]:
        if events:
            self._last_activity = t
        for event in events:
            for output in self.outputs:
                try:
                    output(event)
                except Exception as exc:  # one broken output must not stop the others
                    print(f"warning: loop output failed: {exc!r}", file=sys.stderr)
        return events


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)
