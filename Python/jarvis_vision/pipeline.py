"""Frame -> scene -> verification -> debounced events.

``MonitorPipeline.process`` is the single entry point other components call.
It returns a VerificationResult only when the stable state changes (e.g. the
user just made a mistake, fixed it, or finished the step).
"""
from __future__ import annotations

from typing import Any, Optional

from .detectors.base import Detector
from .models import BuildSpec, Status, VerificationResult
from .temporal import StatusDebouncer
from .verifier import VerifierConfig, verify


class MonitorPipeline:
    def __init__(
        self,
        detector: Detector,
        build: BuildSpec,
        start_step: int = 1,
        config: Optional[VerifierConfig] = None,
        stable_frames: int = 3,
    ) -> None:
        self.detector = detector
        self.build = build
        self.step = start_step
        self.config = config or VerifierConfig()
        self._debounce = StatusDebouncer(stable_frames)
        self.finished = False

    def process(self, frame: Any, timestamp: float) -> Optional[VerificationResult]:
        if self.finished:
            return None
        scene = self.detector.detect(frame, timestamp)
        result = verify(scene, self.build, self.step, self.config)
        event = self._debounce.update(result)
        if event is not None and event.status == Status.CORRECT:
            if self.step >= len(self.build.steps):
                self.finished = True
            else:
                self.step += 1
        return event
