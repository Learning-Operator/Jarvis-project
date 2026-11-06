
"""Provider-independent cloud vision integration for JARVIS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..models import SceneState


@dataclass
class VisionConfig:
    provider: str
    model: str
    domain: str = "lego"


class VisionProvider(Protocol):
    """Contract implemented by Qwen and Gemini adapters."""

    def analyze_image(
        self,
        frame: Any,
        timestamp: float,
        domain: str,
    ) -> SceneState:
        ...

    def analyze_video(
        self,
        video_path: str,
        domain: str,
    ) -> list[SceneState]:
        ...


class CloudVisionDetector:
    """Compatible with the team's Detector protocol."""

    def __init__(
        self,
        config: VisionConfig,
        provider: VisionProvider,
    ) -> None:
        self.config = config
        self.provider = provider

    def detect(
        self,
        frame: Any,
        timestamp: float,
    ) -> SceneState:
        scene = self.provider.analyze_image(
            frame,
            timestamp,
            self.config.domain,
        )

        if scene.domain != self.config.domain:
            raise ValueError(
                "Provider returned an unexpected domain"
            )

        return scene

    def detect_video(
        self,
        video_path: str,
    ) -> list[SceneState]:
        scenes = self.provider.analyze_video(
            video_path,
            self.config.domain,
        )

        for scene in scenes:
            if scene.domain != self.config.domain:
                raise ValueError(
                    "Provider returned an unexpected domain"
                )

        return scenes
