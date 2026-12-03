
"""Fake cloud provider for development and testing."""

from typing import Any

from ..models import SceneState
from ..domains import lego_piece


class MockVisionProvider:
    def analyze_image(
        self,
        frame: Any,
        timestamp: float,
        domain: str,
    ) -> SceneState:

        if domain != "lego":
            raise ValueError("Mock supports LEGO only")

        return SceneState(
            timestamp=timestamp,
            domain=domain,
            entities=[
                lego_piece(
                    piece_type="brick_2x4",
                    color="red",
                    x=2,
                    y=3,
                    layer=0,
                    rotation=0,
                    confidence=0.95,
                )
            ],
            hand_present=False,
        )

    def analyze_video(
        self,
        video_path: str,
        domain: str,
    ) -> list[SceneState]:

        raise NotImplementedError(
            "Real video analysis will be added later."
        )
