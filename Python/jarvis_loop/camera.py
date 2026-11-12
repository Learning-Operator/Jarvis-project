"""Frames for the loop: a webcam, or a recorded video through the same interface.

    source = FrameSource(0)                 # webcam 0
    source = FrameSource("session.mp4")     # replay a recording
    for t, frame in source.frames():        # t: seconds since the first frame
        ...
    source.lost                             # True if a webcam stopped giving frames

A webcam that fails ``max_failures`` reads in a row (``retry_delay`` seconds apart,
so about 1.5 s by default) is treated as lost. A video file simply ends; its
timestamps come from the file, so replays are repeatable. ``close()`` releases
the camera; it is also released when ``frames()`` ends.

Needs opencv-python-headless.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Iterator, Optional, Tuple, Union

import cv2


class FrameSource:
    def __init__(self, source: Union[int, str], max_failures: int = 30,
                 clock: Callable[[], float] = time.monotonic,
                 retry_delay: float = 0.05, sleep: Callable[[float], None] = time.sleep,
                 open_capture: Callable[[Union[int, str]], Any] = cv2.VideoCapture) -> None:
        self.source = source
        self.is_file = isinstance(source, str)
        self.max_failures = max_failures
        self.clock = clock
        self.retry_delay = retry_delay
        self.sleep = sleep
        self.lost = False
        self._cap = open_capture(source)
        if not self._cap.isOpened():
            self._cap.release()
            kind = "video" if self.is_file else "camera"
            raise RuntimeError(f"could not open {kind} {source!r}")
        fps = self._cap.get(cv2.CAP_PROP_FPS) if self.is_file else 0
        self._fps = fps if fps and fps > 0 else 30.0

    def frames(self) -> Iterator[Tuple[float, Any]]:
        start: Optional[float] = None
        failures, index = 0, 0
        try:
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    if self.is_file:
                        return
                    failures += 1
                    if failures >= self.max_failures:
                        self.lost = True
                        return
                    self.sleep(self.retry_delay)  # failed reads can return at once; give the camera time
                    continue
                failures = 0
                if self.is_file:
                    t = index / self._fps
                else:
                    now = self.clock()
                    start = now if start is None else start
                    t = now - start
                index += 1
                yield t, frame
        finally:
            self.close()

    def close(self) -> None:
        self._cap.release()
