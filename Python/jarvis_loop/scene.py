"""What changed in the camera view, for any task (no board map needed). Pure image work, a few ms.

    watcher = SceneWatcher()
    out = watcher.check(settled_frame, step)     # call once per settle; same shape as fastcheck.FastChecker
    out.nothing_changed                          # nothing moved since the last look: the model is not asked
    out.change.box                               # [x0, y0, x1, y1] in the frame: everything this step changed
    out.change.crop                              # one picture for the model: the whole view with the change
                                                 #   boxed in yellow, then that area at the step's start and now
    watcher.step_done(step, observed)            # the current view becomes the next step's starting point

The breadboard check (``fastcheck``) also knows where parts must go, so it can decide on its own.
This one does not know the task, so it never decides (``decision`` is always None). It makes the
model faster, cheaper and more specific instead:

  * the model is asked only when something changed since the last look;
  * the model gets the area that changed, before and now, zoomed, next to the whole view, so a part
    put one spot off is large enough to see and its starting place is right there to compare;
  * the box goes out with a mistake (``correction.box``), so the page can outline where to look.

Frames are compared at a small size (``work_px`` on the long side) in LAB color, so a red part on a
surface of the same brightness still counts; lightness counts half and is matched first, so a
lighting drift is not a change. A change over most of the view (camera bumped, lights switched) is
reported as ``reason="whole view changed"`` without a box: the model then sees the whole frame.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .fastcheck import FastOutcome


@dataclass
class SceneChange:
    changed: bool                                   # anything new since the last look
    first: bool = False                             # the first frame: nothing to compare with yet
    box: Optional[List[int]] = None                 # x0, y0, x1, y1 (frame pixels): changed since the step started
    recent_box: Optional[List[int]] = None          # the same, since the last look
    regions: List[List[int]] = field(default_factory=list)   # each changed region since the step started
    area: float = 0.0                               # changed fraction of the view since the step started
    crop: Optional[np.ndarray] = None               # the picture for the model (BGR)
    timings_ms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"changed": self.changed, "box": self.box, "recent_box": self.recent_box,
                "regions": self.regions, "area": round(self.area, 4)}


BOX_BGR = (0, 230, 255)       # yellow: stands out on red, green and wooden parts alike


class SceneWatcher:
    crop_kind = "scene"           # tells the pipeline and the judge prompt what the crop shows

    def __init__(self, work_px: int = 320, threshold: float = 20.0, lightness_weight: float = 0.5,
                 min_region: float = 0.002, recent_area: float = 0.001, whole_view: float = 0.6,
                 margin: float = 0.75, panel_px: int = 448) -> None:
        """``min_region``: smallest changed region, as a fraction of the view. ``recent_area``: changed
        fraction since the last look that counts as a change. ``whole_view``: above this fraction the
        whole view changed (no box). ``margin``: context added around the box, as a fraction of its size.
        ``panel_px``: height of each panel of the crop."""
        self.work_px = work_px
        self.threshold = threshold
        self.lightness_weight = lightness_weight
        self.min_region = min_region
        self.recent_area = recent_area
        self.whole_view = whole_view
        self.margin = margin
        self.panel_px = panel_px
        self.base: Optional[np.ndarray] = None          # LAB at work size, when the step started
        self.base_frame: Optional[np.ndarray] = None    # BGR frame when the step started (for "before")
        self.last: Optional[np.ndarray] = None
        self.last_frame: Optional[np.ndarray] = None

    # ------------------------------------------------------------ the FastChecker interface

    def check(self, frame: Any, step: int, clock: Any = time.perf_counter) -> FastOutcome:
        change = self.update(frame, clock)
        if change.first:
            return FastOutcome(decision=None, reason="first look at the scene", change=change,
                               timings_ms=change.timings_ms)
        if not change.changed:
            return FastOutcome(decision=None, reason="nothing changed since the last look", nothing_changed=True,
                               change=change, timings_ms=change.timings_ms)
        reason = "whole view changed" if change.box is None and change.area > 0 else "changed area found"
        return FastOutcome(decision=None, reason=reason, change=change, timings_ms=change.timings_ms)

    def step_done(self, step: int = 0, observed: Any = None) -> None:
        """The step is finished: what the camera sees now is the next step's starting point."""
        if self.last is not None:
            self.base, self.base_frame = self.last, self.last_frame

    def reset(self) -> None:
        self.base = self.base_frame = self.last = self.last_frame = None

    # ------------------------------------------------------------ the work

    def update(self, frame: Any, clock: Any = time.perf_counter) -> SceneChange:
        import cv2

        from jarvis_vision.preprocess import load_image

        t0 = clock()
        img = load_image(frame)
        h, w = img.shape[:2]
        scale = self.work_px / max(h, w)
        small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        if self.last is None or self.last.shape != lab.shape:
            self.base = self.last = lab
            self.base_frame = self.last_frame = img
            return SceneChange(changed=False, first=True, timings_ms={"total": _ms(clock() - t0)})

        recent_mask = self._mask(self.last, lab)
        base_mask = self._mask(self.base, lab)
        t1 = clock()
        n = float(lab.shape[0] * lab.shape[1])
        recent_area = float(recent_mask.sum()) / n
        area = float(base_mask.sum()) / n
        change = SceneChange(changed=recent_area >= self.recent_area, area=area)
        if area < self.whole_view:
            to_frame = 1.0 / scale
            change.regions = [self._to_frame(r, to_frame, w, h) for r in self._regions(base_mask, n)]
            recent = self._regions(recent_mask, n)
            if change.regions:
                change.box = _union(change.regions)
            if recent:
                change.recent_box = self._to_frame(_union(recent), to_frame, w, h)
            if change.box is not None and self.base_frame is not None and self.base_frame.shape == img.shape:
                change.crop = self.compose(self.base_frame, img, change.box)
        t2 = clock()
        self.last, self.last_frame = lab, img
        change.timings_ms = {"diff": _ms(t1 - t0), "crop": _ms(t2 - t1), "total": _ms(clock() - t0)}
        return change

    def compose(self, before: np.ndarray, now: np.ndarray, box: List[int]) -> np.ndarray:
        """Whole view (change outlined) | the area at the step's start | the area now. One BGR image."""
        import cv2

        h, w = now.shape[:2]
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        side = max(bw, bh) * (1 + 2 * self.margin)
        side = max(side, 0.35 * min(w, h))         # never zoom so far that its neighbours are cut off
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cx0 = int(max(0, min(w - side, cx - side / 2))) if side < w else 0
        cy0 = int(max(0, min(h - side, cy - side / 2))) if side < h else 0
        cx1, cy1 = int(min(w, cx0 + side)), int(min(h, cy0 + side))
        p = self.panel_px

        def panel(img: np.ndarray, label: str, rect: Optional[List[int]] = None) -> np.ndarray:
            out = img.copy()
            if rect is not None:
                t = max(2, round(max(h, w) / 300))
                cv2.rectangle(out, (rect[0], rect[1]), (rect[2], rect[3]), BOX_BGR, t)
            ph, pw = out.shape[:2]
            out = cv2.resize(out, (max(1, round(pw * p / ph)), p), interpolation=cv2.INTER_AREA)
            cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
            cv2.putText(out, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            return out

        inner = [x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0]
        parts = [panel(now, "WHOLE VIEW NOW", list(box)),
                 panel(before[cy0:cy1, cx0:cx1], "BEFORE THIS STEP", inner),
                 panel(now[cy0:cy1, cx0:cx1], "NOW", inner)]
        gap = np.full((p, 6, 3), 255, np.uint8)
        return np.hstack([parts[0], gap, parts[1], gap, parts[2]])

    # ----------------------------------------------------------- internals

    def _mask(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        import cv2

        b = before.copy()
        b[:, :, 0] += float(np.median(after[:, :, 0]) - np.median(before[:, :, 0]))   # lighting drift
        d = after - b
        d[:, :, 0] *= self.lightness_weight
        mask = (np.sqrt((d * d).sum(axis=2)) > self.threshold).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    def _regions(self, mask: np.ndarray, n: float) -> List[List[int]]:
        import cv2

        count, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for i in range(1, count):
            x, y, bw, bh, a = (int(v) for v in stats[i])
            if a / n >= self.min_region:
                out.append([x, y, x + bw, y + bh])
        return out

    @staticmethod
    def _to_frame(r: List[int], k: float, w: int, h: int) -> List[int]:
        return [max(0, int(r[0] * k)), max(0, int(r[1] * k)), min(w, int(np.ceil(r[2] * k))), min(h, int(np.ceil(r[3] * k)))]


def _union(boxes: List[List[int]]) -> List[int]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


__all__ = ["SceneWatcher", "SceneChange"]
