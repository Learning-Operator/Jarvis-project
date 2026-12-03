

"""Video clip metadata for cloud-based recognition."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path


@dataclass
class VideoClip:
    path: str
    start_time: float = 0.0
    end_time: float | None = None

    def validate(self) -> None:
        video = Path(self.path)

        if not video.is_file():
            raise FileNotFoundError(
                f"Video not found: {self.path}"
            )

        if self.start_time < 0:
            raise ValueError("Start time cannot be negative")

        if self.end_time is not None:
            if self.end_time <= self.start_time:
                raise ValueError(
                    "End time must be after start time"
                )


