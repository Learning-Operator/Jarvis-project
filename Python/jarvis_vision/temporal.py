"""Temporal smoothing so single noisy frames do not trigger corrections."""
from __future__ import annotations

from typing import Optional, Tuple

from .models import Status, VerificationResult


class StatusDebouncer:
    """Publish a status only after it is seen on ``required`` consecutive frames.

    * UNCERTAIN frames (a hand passing through, a blur) are neutral: they neither
      advance nor reset the streak, so a hand in frame does not cancel progress.
    * ``update`` returns a result only when the stable state *changes*; otherwise
      ``None``. Downstream agents get events, not a firehose.
    """

    def __init__(self, required: int = 3) -> None:
        if required < 1:
            raise ValueError("required must be >= 1")
        self.required = required
        self._candidate: Optional[Tuple] = None
        self._streak = 0
        self._stable_sig: Optional[Tuple] = None
        self.current: Optional[VerificationResult] = None

    def update(self, result: VerificationResult) -> Optional[VerificationResult]:
        if result.status == Status.UNCERTAIN:
            return None
        sig = (result.step,) + result.signature()
        if sig == self._candidate:
            self._streak += 1
        else:
            self._candidate = sig
            self._streak = 1
        if self._streak >= self.required and sig != self._stable_sig:
            self._stable_sig = sig
            self.current = result
            return result
        return None
