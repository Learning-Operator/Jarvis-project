"""Slow model calls off the caller's thread.

``PlanPipeline`` hands a ``Job`` (one model look) to a runner instead of waiting for it; the runner
calls the model on a worker thread and hands the answer to ``deliver(job, verdict, error)``. The
deliver function must get back onto the engine's thread (or take the session lock) before it calls
``LoopEngine.on_judgement``, so engine calls never overlap:

    web API:   deliver takes the session lock and calls engine.on_judgement (api.py)
    terminal:  deliver puts the answer on a queue that run_live empties between frames (live.py)
"""
from __future__ import annotations

import queue
import sys
import time
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

Deliver = Callable[["Job", Optional[Dict[str, Any]], Optional[BaseException]], None]


@dataclass
class Job:
    kind: str                       # "judge": no fast verdict, the model decides | "confirm": check a fast verdict
    step: int
    settle_id: int
    t: float                        # session time of the settle
    settled_at: float               # the pipeline's clock at the settle, for settle-to-event timings
    run: Callable[[], Dict[str, Any]] = field(repr=False)
    fast_status: Optional[str] = None
    model_ms: float = 0.0


class JudgeRunner:
    """Runs jobs on an executor (one worker thread of its own by default)."""

    def __init__(self, deliver: Deliver, executor: Optional[Executor] = None) -> None:
        self.deliver = deliver
        self.executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="jarvis-judge")

    def submit(self, job: Job) -> None:
        self.executor.submit(self._run, job)

    def _run(self, job: Job) -> None:
        t0 = time.perf_counter()
        verdict, error = None, None
        try:
            verdict = job.run()
        except Exception as exc:  # reported to the engine as a vision failure
            error = exc
        job.model_ms = round((time.perf_counter() - t0) * 1000, 1)
        try:
            self.deliver(job, verdict, error)
        except Exception as exc:
            print(f"warning: delivering a model answer failed: {exc!r}", file=sys.stderr)


class InlineRunner:
    """Runs each job at once on the caller's thread (tests, and replaying a video deterministically)."""

    def __init__(self, deliver: Deliver) -> None:
        self.deliver = deliver

    def submit(self, job: Job) -> None:
        JudgeRunner._run(self, job)  # type: ignore[arg-type]


def queue_runner() -> "tuple[JudgeRunner, queue.Queue]":
    """A runner whose answers wait on a queue, for a loop that drains it on its own thread."""
    answers: "queue.Queue" = queue.Queue()
    return JudgeRunner(lambda job, verdict, error: answers.put((job, verdict, error))), answers


__all__ = ["Job", "JudgeRunner", "InlineRunner", "queue_runner"]
