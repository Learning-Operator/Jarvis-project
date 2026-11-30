"""Synthetic breadboard photos for tests: a board drawn with cv2, seen under a perspective, with
fake LEDs, resistors and jumper wires in given holes. Nothing here is a real camera image.

    scene = SynthBoard("breadboard_half", seed=3)
    frame = scene.frame([{"kind": "resistor", "holes": ["c1", "c5"]},
                         {"kind": "led", "holes": ["d5", "d6"]},
                         {"kind": "wire", "holes": ["a6", "t-6"]},
                         {"kind": "wire", "holes": ["a1"], "off": "left"}])   # to an off-board pin
    grid = scene.grid()          # BoardGrid from the true corners (what a user would click)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .board import BoardGrid, board_def

PITCH = 24          # px per hole pitch when drawing the flat board


class SynthBoard:
    def __init__(self, board: str = "breadboard_half", seed: int = 0, size: Tuple[int, int] = (640, 480),
                 tilt: float = 0.08, fill: float = 0.78) -> None:
        import cv2

        self.board = board
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.flat = BoardGrid.from_corners(_unit_corners(board), board, px_per_pitch=PITCH)
        w, h = self.flat.rect_size
        # where the flat board's outline lands in the camera image: centred, scaled, randomly tilted
        W, H = size
        scale = min(W * fill / w, H * fill / h)
        cx, cy = W / 2, H / 2
        quad = np.float32([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) * scale
        quad += self.rng.uniform(-tilt, tilt, quad.shape).astype(np.float32) * np.float32([w, h]) * scale
        angle = self.rng.uniform(-0.12, 0.12)
        rot = np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        quad = quad @ rot.T + np.float32([cx, cy])
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        self.h = cv2.getPerspectiveTransform(src, quad)
        self.table = self._table()

    def _table(self) -> np.ndarray:
        import cv2

        W, H = self.size
        noise = self.rng.integers(0, 40, (H // 8 + 1, W // 8 + 1, 1)).astype(np.uint8)
        noise = cv2.resize(noise, (W, H), interpolation=cv2.INTER_LINEAR)[:, :, None]
        return np.clip(np.full((H, W, 3), (70, 95, 120), np.int16) + noise, 0, 255).astype(np.uint8)

    def corners(self) -> List[Tuple[float, float]]:
        """True image positions of holes a1, aN, jN, j1."""
        n = self.flat.columns
        pts = [self.flat.rect_xy(h) for h in ("a1", f"a{n}", f"j{n}", "j1")]
        return [tuple(map(float, p)) for p in _apply(self.h, pts)]

    def grid(self, px_per_pitch: int = 16, jitter: float = 0.0) -> BoardGrid:
        """The grid a user would make by clicking the corners (``jitter``: click error in px)."""
        pts = [(x + self.rng.normal(0, jitter), y + self.rng.normal(0, jitter)) if jitter else (x, y)
               for x, y in self.corners()]
        return BoardGrid.from_corners(pts, self.board, image_size=self.size, px_per_pitch=px_per_pitch)

    # ------------------------------------------------------------- drawing

    def flat_image(self, parts: Sequence[Dict[str, Any]] = ()) -> np.ndarray:
        import cv2

        g = self.flat
        w, h = g.rect_size
        img = np.full((h, w, 3), (215, 228, 235), np.uint8)        # cream plastic (BGR)
        p = PITCH
        # centre gap groove
        y_e, y_f = g.rect_xy("e1")[1], g.rect_xy("f1")[1]
        cv2.rectangle(img, (0, int((y_e + y_f) / 2 - p * 0.35)), (w, int((y_e + y_f) / 2 + p * 0.35)), (190, 203, 210), -1)
        if g.rails:
            for row, color in (("t+", (40, 40, 200)), ("t-", (200, 90, 30)), ("b-", (200, 90, 30)), ("b+", (40, 40, 200))):
                y = g.rect_xy(f"{row}1")[1]
                off = -0.6 * p if row in ("t+", "b-") else 0.6 * p
                if row == "b+":
                    off = 0.6 * p
                cv2.line(img, (int(p), int(y + off)), (int(w - p), int(y + off)), color, 2)
        for name in g.holes():
            x, y = g.rect_xy(name)
            s = int(p * 0.16)
            cv2.rectangle(img, (int(x) - s, int(y) - s), (int(x) + s, int(y) + s), (60, 60, 60), -1)
        for part in parts:
            _draw_part(img, g, part)
        return img

    def frame(self, parts: Sequence[Dict[str, Any]] = (), noise: float = 2.0, gain: float = 1.0,
              seed: Optional[int] = None) -> np.ndarray:
        """A camera frame of the board with these parts. ``gain``: overall brightness (lighting)."""
        import cv2

        flat = self.flat_image(parts)
        W, H = self.size
        warped = cv2.warpPerspective(flat, self.h, (W, H), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full(flat.shape[:2], 255, np.uint8), self.h, (W, H), flags=cv2.INTER_NEAREST)
        out = np.where(mask[:, :, None] > 0, warped, self.table).astype(np.float32) * gain
        rng = np.random.default_rng(seed)
        out += rng.normal(0, noise, out.shape) if noise else 0
        return np.clip(out, 0, 255).astype(np.uint8)


def _unit_corners(board: str) -> List[Tuple[float, float]]:
    """Corners for the flat drawing: the flat grid maps holes to themselves."""
    columns, rails = board_def(board)
    probe = BoardGrid(board, columns, rails, [(0, 0), (100, 0), (100, 100), (0, 100)], None, PITCH)
    return [probe.rect_xy(h) for h in ("a1", f"a{columns}", f"j{columns}", "j1")]


def _apply(h: np.ndarray, pts: Sequence[Tuple[float, float]]) -> np.ndarray:
    a = np.asarray(pts, dtype=np.float64)
    r = np.c_[a, np.ones(len(a))] @ h.T
    return r[:, :2] / r[:, 2:3]


def _draw_part(img: np.ndarray, g: BoardGrid, part: Dict[str, Any]) -> None:
    import cv2

    p = PITCH
    kind = part.get("kind")
    holes = [g.rect_xy(h) for h in part.get("holes", [])]
    pts = [tuple(int(round(v)) for v in xy) for xy in holes]
    if kind == "led":
        (x1, y1), (x2, y2) = holes
        c = (int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2)))
        color = tuple(part.get("color", (30, 30, 220)))
        cv2.circle(img, c, int(p * 0.95), tuple(max(0, v - 40) for v in color), -1)   # rim
        cv2.circle(img, c, int(p * 0.8), color, -1)
        cv2.circle(img, (c[0] - int(p * 0.25), c[1] - int(p * 0.25)), int(p * 0.2), (200, 200, 255), -1)
    elif kind == "resistor":
        a, b = np.asarray(holes[0]), np.asarray(holes[1])
        cv2.line(img, pts[0], pts[1], (140, 140, 140), max(2, int(p * 0.22)))     # legs (about 0.6 mm)
        for q in pts:
            cv2.circle(img, q, int(p * 0.16), (110, 110, 110), -1)
        mid, d = (a + b) / 2, (b - a) / max(1e-6, np.linalg.norm(b - a))
        half = min(1.2 * p, np.linalg.norm(b - a) / 2 - 0.4 * p)
        n = np.array([-d[1], d[0]])
        body = np.array([mid - d * half + n * 0.42 * p, mid + d * half + n * 0.42 * p,
                         mid + d * half - n * 0.42 * p, mid - d * half - n * 0.42 * p], np.int32)
        cv2.fillConvexPoly(img, body, (120, 190, 225))
        for k, band in enumerate(((0, 0, 200), (0, 0, 200), (20, 80, 140))):
            c = mid + d * half * (-0.6 + 0.4 * k)
            q = np.array([c - d * 0.12 * p + n * 0.42 * p, c + d * 0.12 * p + n * 0.42 * p,
                          c + d * 0.12 * p - n * 0.42 * p, c - d * 0.12 * p - n * 0.42 * p], np.int32)
            cv2.fillConvexPoly(img, q, band)
    elif kind == "wire":
        color = tuple(part.get("color", (30, 30, 30)))
        if part.get("off"):
            x, y = holes[0]
            w, h = g.rect_size
            end = {"left": (0, y), "right": (w - 1, y), "up": (x, 0), "down": (x, h - 1)}[part["off"]]
            pts = [pts[0], tuple(int(v) for v in end)]
        cv2.line(img, pts[0], pts[1], color, max(3, int(p * 0.3)))
        for q in pts[: len(holes)]:
            cv2.circle(img, q, int(p * 0.22), color, -1)
    else:
        raise ValueError(f"unknown synthetic part kind {kind!r}")


__all__ = ["SynthBoard"]
