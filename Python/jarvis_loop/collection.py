"""Collect a small recent window and select clear, changed frames for a model check."""
from collections import deque

import cv2
import numpy as np

from jarvis_vision.preprocess import sharpness
from .change import change_mask


class FrameCollector:
    def __init__(self, gate, interval=5.0):
        self.gate = gate
        self.interval = interval
        self.samples = deque(maxlen=4)
        self.reference = None
        self.previous = None
        self.last_image = None
        self.last_selected = None
        self.last_step = None
        self.received = self.selected = self.duplicates = 0
        self.reason = "waiting_for_camera"
        self.moving = False
        self.first_received = None
        self.stale_results = 0

    def invalidate(self):
        self.reference = None

    def select(self, frame, timestamp, step, allow_select=True):
        self.received += 1
        if self.first_received is None:
            self.first_received = timestamp
        self.gate.update(frame)
        self.moving = self.gate.last_motion > self.gate.motion_threshold
        since = timestamp - (self.last_selected if self.last_selected is not None else self.first_received)
        # A handheld task rarely becomes perfectly still. Bound the wait and let the
        # vision model inspect the clearest recent view rather than starving it.
        bounded_wait = since >= max(8.0, self.interval * 2)
        score = sharpness(frame)
        if score < (2.0 if bounded_wait else self.gate.min_sharpness):
            self.samples.clear()
            self.reason = "waiting_for_focus"
            return None
        self.samples.append((timestamp, score, frame.copy()))
        if (self.moving or self.gate._still < self.gate.still_frames) and not bounded_wait:
            self.reason = "waiting_for_stillness" if self.moving else "collecting"
            return None
        if not allow_select or (self.last_selected is not None and timestamp - self.last_selected < self.interval):
            self.reason = "collecting"
            return None
        # Select from the latest second so an old sharp frame cannot override a new placement.
        recent = [sample for sample in self.samples if timestamp - sample[0] <= 1.0]
        selected = max(recent, key=lambda sample: sample[1])[2]
        height, width = selected.shape[:2]
        small = cv2.resize(selected, (480, max(1, round(height * 480 / width))))
        lab = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        if self.reference is not None and self.reference.shape == lab.shape and self.last_step == step:
            mask, _ = change_mask(self.reference, lab, clean=False)
            _, _, components, _ = cv2.connectedComponentsWithStats(mask)
            largest_change = max(components[1:, cv2.CC_STAT_AREA], default=0)
            refresh_due = timestamp - self.last_selected >= max(30.0, self.interval * 3)
            if largest_change < 8 and not refresh_due:
                self.duplicates += 1
                self.reason = "no_relevant_change"
                return None
        self.previous = self.last_image
        self.last_image = selected.copy()
        self.reference = lab
        self.last_selected, self.last_step = timestamp, step
        self.selected += 1
        self.reason = "selected_best_recent_view" if bounded_wait else "selected_clear_frame"
        return selected

    def selected_is_current(self, latest=None):
        """A result for an earlier pose cannot certify a substantially changed workspace."""
        if self.last_image is None:return False
        if latest is None:
            if not self.samples:return False
            latest=self.samples[-1][2]
        def lab(frame):
            small=cv2.resize(frame,(240,180))
            return cv2.cvtColor(cv2.GaussianBlur(small,(3,3),0),cv2.COLOR_BGR2LAB).astype(np.float32)
        first,now=lab(self.last_image),lab(latest)
        mask,_=change_mask(first,now,clean=False)
        _,_,components,_=cv2.connectedComponentsWithStats(mask)
        largest=max(components[1:,cv2.CC_STAT_AREA],default=0)
        return largest < .006*mask.size

    def state(self):
        return {"received": self.received, "selected": self.selected, "duplicates_skipped": self.duplicates,
                "stale_results_discarded":self.stale_results, "buffered": len(self.samples), "reason": self.reason, "interval_s": self.interval}
