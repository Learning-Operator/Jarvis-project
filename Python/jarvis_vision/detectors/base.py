"""Detector interface: pixels in, structured scene out.

Everything vision-model specific (VLM API calls, YOLO weights, classical
color/blob detection, fiducial-marker calibration) lives behind this interface.
The verifier never sees an image.
"""
from __future__ import annotations

from typing import Any, Iterable, Iterator, Protocol

from ..models import SceneState


class Detector(Protocol):
    def detect(self, frame: Any, timestamp: float) -> SceneState:
        """Turn one camera frame into a SceneState."""
        ...


class ReplayDetector:
    """Returns pre-recorded SceneStates, ignoring the frame.

    Used for tests, demos, and for evaluating verification logic before any
    real detector exists.
    """

    def __init__(self, scenes: Iterable[SceneState]) -> None:
        self._it: Iterator[SceneState] = iter(list(scenes))

    def detect(self, frame: Any, timestamp: float) -> SceneState:
        scene = next(self._it)
        scene.timestamp = timestamp
        return scene
