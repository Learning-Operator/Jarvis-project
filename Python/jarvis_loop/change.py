"""What changed on the breadboard since the last look, and which holes it covers. Pure geometry.

    detector = ChangeDetector(grid)
    change = detector.update(settled_frame)      # call once per settle (FrameGate said so)
    change.changed                               # anything new since the last settled frame?
    change.blobs                                 # what is different since the step started, per blob:
                                                 #   added or removed, box, centre, axis, candidate leg holes
    change.box                                   # [x0, y0, x1, y1] in the camera image
    change.crop                                  # the changed area, top-down, holes labelled (for a model)
    detector.step_done()                         # the current frame becomes the step's starting point

Frames are compared in the rectified (top-down) board image, in LAB color: FrameGate's grayscale
misses a red part on a cream board of the same brightness. Lightness counts half, and both frames'
lightness is matched first, so a lighting drift is not a change.

Two references are kept:
  * ``last``: the previous settled frame. ``changed``, ``box`` and ``crop`` describe this difference:
    what the user just did.
  * ``base``: the frame when the current step started. ``blobs`` describe this difference: everything
    the step added, wherever it now is. A part moved one hole over shows as one whole part in its new
    place, not as two thin slivers, which is what comparing with ``last`` alone would give.

Leg holes: for an elongated blob (resistor, jumper) the two ends along its main axis, pulled in by
half the local width and snapped to the nearest hole (``None`` when the end is off the board: a wire
to an Arduino pin). A compact blob (an LED dome seen from above hides its legs) gets no ends; the fast
check fits the expected footprint to its centre instead.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .board import BoardGrid


@dataclass
class Blob:
    kind: str                                   # "added" | "removed"
    area: float                                 # in hole pitches squared
    rect_box: Tuple[int, int, int, int]         # x0, y0, x1, y1 in the rectified image
    box: List[int]                              # the same in the camera image
    centre: Tuple[float, float]                 # rectified px
    centre_hole: Optional[str]
    axis: Tuple[float, float]                   # unit vector of the main axis (rectified)
    length: float                               # pitches along the main axis
    width: float                                # pitches across it
    elongated: bool
    ends: List[Tuple[float, float]] = field(default_factory=list)       # rectified px, inset ends
    legs: List[Optional[str]] = field(default_factory=list)             # snapped holes of ``ends``
    leg_residual: List[float] = field(default_factory=list)             # pitches from end to that hole
    holes: List[str] = field(default_factory=list)                      # holes the blob covers

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "area": round(self.area, 2), "box": self.box, "centre_hole": self.centre_hole,
                "elongated": self.elongated, "length": round(self.length, 2), "width": round(self.width, 2),
                "legs": self.legs, "holes": self.holes[:20]}


@dataclass
class Change:
    changed: bool                               # different from the last settled frame
    first: bool = False                         # no earlier frame to compare with
    blobs: List[Blob] = field(default_factory=list)           # vs the step's starting frame
    recent: List[Blob] = field(default_factory=list)          # vs the last settled frame
    hole_scores: Dict[str, float] = field(default_factory=dict)   # vs the step start, 0..1, top holes
    box: Optional[List[int]] = None             # camera image px of what just changed (or the step's blobs)
    rect_box: Optional[Tuple[int, int, int, int]] = None
    crop: Optional[np.ndarray] = None           # top-down crop with hole labels (BGR)
    timings_ms: Dict[str, float] = field(default_factory=dict)

    @property
    def added(self) -> List[Blob]:
        return [b for b in self.blobs if b.kind == "added"]

    def to_dict(self) -> Dict[str, Any]:
        return {"changed": self.changed, "first": self.first, "blobs": [b.to_dict() for b in self.blobs],
                "box": self.box, "timings_ms": self.timings_ms,
                "hole_scores": {k: round(v, 2) for k, v in self.hole_scores.items()}}


def change_mask(before, after, threshold=22.0, lightness_weight=0.5, clean=True):
    import cv2

    b = before.copy()
    b[:, :, 0] += float(np.median(after[:, :, 0]) - np.median(before[:, :, 0]))   # lighting drift
    d = after - b
    d[:, :, 0] *= lightness_weight
    delta = np.sqrt((d * d).sum(axis=2))
    mask = (delta > threshold).astype(np.uint8)
    if clean:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask, delta


class ChangeDetector:
    def __init__(self, grid: BoardGrid, threshold: float = 22.0, min_area: float = 0.25,
                 recent_area: float = 0.15, lightness_weight: float = 0.5, crop_pitch: int = 52,
                 crop_margin: float = 2.0) -> None:
        """``threshold``: LAB distance that counts as changed. ``min_area``: smallest blob, in hole
        pitches squared. ``recent_area``: changed area (pitches squared) that makes ``changed`` true."""
        self.grid = grid
        self.threshold = threshold
        self.min_area = min_area
        self.recent_area = recent_area
        self.lightness_weight = lightness_weight
        self.crop_pitch = crop_pitch
        self.crop_margin = crop_margin
        self.base: Optional[np.ndarray] = None    # LAB float32, rectified
        self.last: Optional[np.ndarray] = None
        self.last_rect: Optional[np.ndarray] = None   # BGR rectified, for crops
        self._hole_px = {h: grid.rect_xy(h) for h in grid.holes()}

    # ------------------------------------------------------------ public

    def reset(self) -> None:
        self.base = self.last = self.last_rect = None

    def step_done(self) -> None:
        """The step is finished: what is on the board now is the next step's starting point."""
        if self.last is not None:
            self.base = self.last

    def update(self, frame: np.ndarray, clock: Any = time.perf_counter) -> Change:
        import cv2

        t0 = clock()
        grid = self.grid
        if grid.image_size and (frame.shape[1], frame.shape[0]) != tuple(grid.image_size):
            grid = self.grid = grid.for_image(frame.shape[1], frame.shape[0])
            self._hole_px = {h: grid.rect_xy(h) for h in grid.holes()}
        rect = grid.rectify(frame)
        lab = cv2.cvtColor(cv2.GaussianBlur(rect, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        t1 = clock()
        timings = {"rectify": _ms(t1 - t0)}
        if self.last is None:
            self.base = self.last = lab
            self.last_rect = rect
            timings["total"] = _ms(clock() - t0)
            return Change(changed=False, first=True, timings_ms=timings)

        recent_mask, _ = self._mask(self.last, lab)
        base_mask, base_delta = self._mask(self.base, lab)
        t2 = clock()
        timings["diff"] = _ms(t2 - t1)
        board_color = np.median(self.base.reshape(-1, 3), axis=0)
        recent = self._blobs(recent_mask, self.last, lab, board_color)
        blobs = self._blobs(base_mask, self.base, lab, board_color)
        t3 = clock()
        timings["blobs"] = _ms(t3 - t2)
        p2 = grid.px_per_pitch ** 2
        changed = sum(b.area for b in recent) >= self.recent_area or float(recent_mask.sum()) / p2 >= self.recent_area * 4
        scores = self._hole_scores(base_delta)
        show = recent if recent else blobs
        change = Change(changed=changed, blobs=blobs, recent=recent, hole_scores=scores)
        if show:
            x0 = min(b.rect_box[0] for b in show)
            y0 = min(b.rect_box[1] for b in show)
            x1 = max(b.rect_box[2] for b in show)
            y1 = max(b.rect_box[3] for b in show)
            change.rect_box = (x0, y0, x1, y1)
            change.box = grid.rect_box_to_image(x0, y0, x1, y1)
            change.crop = self.labelled_crop(rect, change.rect_box, [h for b in show for h in b.legs if h])
        timings["crop"] = _ms(clock() - t3)
        self.last, self.last_rect = lab, rect
        timings["total"] = _ms(clock() - t0)
        change.timings_ms = timings
        return change

    # ----------------------------------------------------------- internals

    def _mask(self, before: np.ndarray, after: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return change_mask(before, after, self.threshold, self.lightness_weight)

    def _blobs(self, mask: np.ndarray, before: np.ndarray, after: np.ndarray, board: np.ndarray) -> List[Blob]:
        import cv2

        grid = self.grid
        p = grid.px_per_pitch
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out: List[Blob] = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA] / (p * p)
            if area < self.min_area:
                continue
            ys, xs = np.nonzero(labels == i)
            pts = np.c_[xs, ys].astype(np.float64)
            mean = pts.mean(axis=0)
            cov = np.cov((pts - mean).T) if len(pts) > 2 else np.eye(2)
            vals, vecs = np.linalg.eigh(cov)
            axis = vecs[:, int(np.argmax(vals))]
            normal = np.array([-axis[1], axis[0]])
            along = (pts - mean) @ axis
            across = (pts - mean) @ normal
            length = (along.max() - along.min() + 1) / p
            width = (across.max() - across.min() + 1) / p
            elongated = length >= 1.8 * max(width, 0.3) and length >= 1.5
            ends, legs, resid = [], [], []
            if elongated:
                for sign in (-1, 1):
                    extreme = along.max() if sign > 0 else along.min()
                    near = np.abs(along - extreme) < 0.5 * p
                    local = (across[near].max() - across[near].min() + 1) if near.any() else 1.0
                    inset = min(local / 2, 0.35 * p)
                    centre_across = float(np.median(across[near])) if near.any() else 0.0
                    e = mean + axis * (extreme - sign * inset) + normal * centre_across
                    hole = grid.rect_to_hole(e[0], e[1], max_dist=0.6)
                    ends.append((float(e[0]), float(e[1])))
                    legs.append(hole)
                    resid.append(_dist_pitch(grid, e, hole))
            x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
            x1, y1 = x0 + stats[i, cv2.CC_STAT_WIDTH] - 1, y0 + stats[i, cv2.CC_STAT_HEIGHT] - 1
            sel = labels == i
            d_after = float(np.median(np.linalg.norm(after[sel] - board, axis=1)))   # median: hole pixels are a minority
            d_before = float(np.median(np.linalg.norm(before[sel] - board, axis=1)))
            covered = [h for h, (hx, hy) in self._hole_px.items()
                       if 0 <= int(hy) < mask.shape[0] and 0 <= int(hx) < mask.shape[1] and labels[int(hy), int(hx)] == i]
            out.append(Blob(
                kind="added" if d_after >= d_before else "removed", area=area,
                rect_box=(int(x0), int(y0), int(x1), int(y1)), box=grid.rect_box_to_image(x0, y0, x1, y1),
                centre=(float(mean[0]), float(mean[1])), centre_hole=grid.rect_to_hole(mean[0], mean[1], 0.75),
                axis=(float(axis[0]), float(axis[1])), length=float(length), width=float(width),
                elongated=bool(elongated), ends=ends, legs=legs, leg_residual=resid, holes=covered))
        out.sort(key=lambda b: -b.area)
        return out

    def _hole_scores(self, delta: np.ndarray, top: int = 40) -> Dict[str, float]:
        r = max(1, int(self.grid.px_per_pitch * 0.35))
        scores = {}
        h, w = delta.shape
        for name, (x, y) in self._hole_px.items():
            xi, yi = int(round(x)), int(round(y))
            patch = delta[max(0, yi - r): min(h, yi + r + 1), max(0, xi - r): min(w, xi + r + 1)]
            if patch.size:
                s = float(np.clip(patch.mean() / (2 * self.threshold), 0, 1))
                if s > 0.25:
                    scores[name] = s
        return dict(sorted(scores.items(), key=lambda kv: -kv[1])[:top])

    def labelled_crop(self, rect: np.ndarray, box: Tuple[int, int, int, int], marks: List[str]) -> np.ndarray:
        """Set-of-marks crop: the area around ``box``, scaled so a pitch is ``crop_pitch`` px, every
        hole labelled with its name and ``marks`` (candidate leg holes) circled."""
        import cv2

        p = self.grid.px_per_pitch
        m = int(self.crop_margin * p)
        h, w = rect.shape[:2]
        x0, y0 = max(0, box[0] - m), max(0, box[1] - m)
        x1, y1 = min(w, box[2] + m + 1), min(h, box[3] + m + 1)
        s = self.crop_pitch / p
        crop = cv2.resize(rect[y0:y1, x0:x1], (max(1, int((x1 - x0) * s)), max(1, int((y1 - y0) * s))),
                          interpolation=cv2.INTER_CUBIC)
        for name, (hx, hy) in self._hole_px.items():
            if not (x0 <= hx < x1 and y0 <= hy < y1):
                continue
            cx, cy = int((hx - x0) * s), int((hy - y0) * s)
            mark = name in marks
            if mark:
                cv2.circle(crop, (cx, cy), int(self.crop_pitch * 0.42), (0, 200, 255), 2)
            cv2.putText(crop, name, (cx - int(self.crop_pitch * 0.4), cy - int(self.crop_pitch * 0.18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(crop, name, (cx - int(self.crop_pitch * 0.4), cy - int(self.crop_pitch * 0.18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255) if not mark else (0, 220, 255), 1, cv2.LINE_AA)
        return crop


def _dist_pitch(grid: BoardGrid, pt: np.ndarray, hole: Optional[str]) -> float:
    if hole is None:
        return float("inf")
    hx, hy = grid.rect_xy(hole)
    return float(np.hypot(pt[0] - hx, pt[1] - hy) / grid.px_per_pitch)


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 2)


__all__ = ["ChangeDetector", "Change", "Blob"]
