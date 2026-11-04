"""Baseline detector from classical image processing: calibrated photo -> SceneState.

No training needed. Pipeline:

    photo -> white balance -> warp to top-down stud grid (BoardCalibration)
          -> median color of every stud cell -> palette color per stud
          -> studs that are not the baseplate color, grouped into same-color rectangles
          -> one LEGO entity per rectangle

It gives the team real detections on real photos while trained detectors are
built, and a reference to compare them against in the eval harness.

Known limits (by design; a single top-down view cannot do better):
  * Flat builds only: ``layer`` is always 0, stacked parts are not seen.
  * Bricks and plates look the same from above; ``kind_prefix`` picks the name.
  * Two touching parts of the same color merge into one region. Rectangular
    merges look like one bigger part; non-rectangular ones are reported with
    confidence below the verifier's threshold, so it says "uncertain", not "wrong".
  * No hand detection; pass ``hand_present`` from a hand detector, or gate
    frames with ``preprocess.FrameGate`` first.

Needs numpy and opencv-python-headless:

    from jarvis_vision.detectors.color_grid import ColorGridDetector
"""
from __future__ import annotations

from collections import deque
from typing import Any, List, Optional, Tuple

import numpy as np

from ..colors import ColorClassifier, stud_cell_colors
from ..domains import lego_piece
from ..models import Entity, SceneState
from ..preprocess import BoardCalibration, load_image, white_balance

AMBIGUOUS_CONFIDENCE = 0.4


def _regions(names: np.ndarray, background: str) -> List[List[Tuple[int, int]]]:
    """4-connected groups of same-colored, non-background cells, as lists of (x, y)."""
    rows, cols = names.shape
    seen = np.zeros((rows, cols), dtype=bool)
    groups = []
    for y in range(rows):
        for x in range(cols):
            if seen[y, x] or names[y, x] == background:
                continue
            color, group, queue = names[y, x], [], deque([(x, y)])
            seen[y, x] = True
            while queue:
                cx, cy = queue.popleft()
                group.append((cx, cy))
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < cols and 0 <= ny < rows and not seen[ny, nx] and names[ny, nx] == color:
                        seen[ny, nx] = True
                        queue.append((nx, ny))
            groups.append(group)
    return groups


def region_to_entity(cells: List[Tuple[int, int]], color: str, confidence: float,
                     kind_prefix: str = "brick") -> Entity:
    """A group of stud cells -> one LEGO entity (anchor = lowest x, lowest y; rotation 0 = long side along x)."""
    xs, ys = [c[0] for c in cells], [c[1] for c in cells]
    x0, y0 = min(xs), min(ys)
    w, h = max(xs) - x0 + 1, max(ys) - y0 + 1
    rotation = 0 if w >= h else 90
    short, long_ = sorted((w, h))
    if len(cells) != w * h:
        confidence = min(confidence, AMBIGUOUS_CONFIDENCE)
    return lego_piece(f"{kind_prefix}_{short}x{long_}", color, x0, y0, 0, rotation, round(confidence, 3))


class ColorGridDetector:
    """``Detector`` for flat builds on a calibrated baseplate, using color alone.

    ``background``: the baseplate color name in the classifier's palette.
    ``reference``: optional (x, y, w, h) box over a white/gray patch in the raw
    photo; when given, colors are white-balanced against it first. Without it no
    white balance is applied (see ``preprocess.white_balance`` for why).
    """

    def __init__(self, calibration: BoardCalibration, background: str = "green",
                 classifier: Optional[ColorClassifier] = None, kind_prefix: str = "brick",
                 reference: Optional[Tuple[int, int, int, int]] = None, inset: float = 0.25) -> None:
        self.calibration = calibration
        self.classifier = classifier or ColorClassifier()
        if background not in self.classifier.names:
            raise ValueError(f"background {background!r} is not in the palette")
        self.background = background
        self.kind_prefix = kind_prefix
        self.reference = reference
        self.inset = inset

    def detect(self, frame: Any, timestamp: float, hand_present: bool = False) -> SceneState:
        cal = self.calibration
        img = load_image(frame)
        if self.reference is not None:
            img = white_balance(img, self.reference)
        top_down = cal.rectify(img)
        cells = stud_cell_colors(top_down, cal.studs_x, cal.studs_y, cal.px_per_stud, self.inset)
        names, conf = self.classifier.classify_cells(cells)
        entities = []
        for group in _regions(names, self.background):
            x, y = group[0]
            mean_conf = float(np.mean([conf[cy, cx] for cx, cy in group]))
            entities.append(region_to_entity(group, str(names[y, x]), mean_conf, self.kind_prefix))
        entities.sort(key=lambda e: (e.location[1], e.location[0]))
        return SceneState(timestamp=timestamp, entities=entities, hand_present=hand_present, domain="lego")


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Detect parts in a photo of a calibrated baseplate; prints a SceneState.")
    ap.add_argument("photo")
    ap.add_argument("--calibration", required=True, help="JSON from: python3 -m jarvis_vision.preprocess calibrate")
    ap.add_argument("--background", default="green", help="baseplate color name (default: green)")
    ap.add_argument("--kind-prefix", default="brick", help="'brick' or 'plate' (they look the same from above)")
    ap.add_argument("--out", help="write the SceneState JSON here instead of printing it")
    args = ap.parse_args(argv)

    cal = BoardCalibration.from_dict(json.loads(Path(args.calibration).read_text()))
    scene = ColorGridDetector(cal, args.background, kind_prefix=args.kind_prefix).detect(args.photo, 0.0)
    text = json.dumps(scene.to_dict(), indent=2)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
