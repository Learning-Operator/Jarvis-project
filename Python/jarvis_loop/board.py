"""A breadboard's holes in the camera image: map the board once, then go between holes and pixels.

    grid = BoardGrid.from_corners([(102, 88), (530, 80), (538, 300), (98, 310)], "breadboard_half")
    grid.hole_px("e12")              # (x, y) in the camera image
    grid.pixel_to_hole(300, 190)     # "e12", or None off the grid
    grid.holes_in_box(250, 150, 330, 220)
    top_down = grid.rectify(frame)   # the board seen straight from above, one hole every px_per_pitch
    grid.save("board.json"); BoardGrid.load("board.json")

**Corners** are the centres of four holes, in this order: a1 (TL), aN (TR), jN (BR), j1 (BL), where N
is the last column. Holes are a precise, maker-independent reference (board edges and margins vary
between brands). Whichever way the board lies in the picture, a1 is the first corner.

Hole names follow jarvis_circuit (``a1`` ... ``j30``, rails ``t+5``, ``t-5``, ``b-5``, ``b+5``) and
the board types are jarvis_circuit's (``breadboard_half`` 30 columns, ``breadboard_full`` 63,
``breadboard_mini`` 17 with no rails). Layout across the board, in hole pitches from row a:

    t+  -3.0     t-  -2.0     a..e  0..4     (centre gap)     f..j  7..11     b-  13.0     b+  14.0

Rail holes are placed in line with the terminal columns. Real boards group rail holes in fives
with small offsets; that does not matter here, because every hole of a rail is the same node.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

ROWS = "abcdefghij"
ROW_Y: Dict[str, float] = {"t+": -3.0, "t-": -2.0, "a": 0, "b": 1, "c": 2, "d": 3, "e": 4,
                           "f": 7, "g": 8, "h": 9, "i": 10, "j": 11, "b-": 13.0, "b+": 14.0}
RAIL_ROWS = ("t+", "t-", "b-", "b+")
MARGIN = 1.5          # pitches of board shown beyond the outermost holes in the rectified image

Point = Tuple[float, float]


def board_def(board: str) -> Tuple[int, bool]:
    """(columns, rails) for a jarvis_circuit board id (breadboard_half, breadboard_full, breadboard_mini)."""
    from jarvis_circuit import default_library

    found = default_library().board(board)
    if found is None:
        known = ", ".join(sorted(default_library().boards))
        raise ValueError(f"unknown board {board!r}; use one of {known}")
    return found.columns, found.rails


def split_hole(name: str) -> Tuple[str, int]:
    """("e", 12) for "e12", ("t-", 5) for "t-5". Raises ValueError for anything else."""
    text = str(name).strip().lower()
    row = text[:2] if text[:2] in RAIL_ROWS else text[:1]
    try:
        col = int(text[len(row):])
    except ValueError:
        raise ValueError(f"{name!r} is not a breadboard hole") from None
    if row not in ROW_Y:
        raise ValueError(f"{name!r} is not a breadboard hole")
    return row, col


def node(name: str) -> str:
    """The metal strip a hole is in (same naming as jarvis_circuit's BoardDef.node)."""
    row, col = split_hole(name)
    if row in RAIL_ROWS:
        return f"rail:{row}"
    return f"strip:{col}:{'top' if row in 'abcde' else 'bottom'}"


@dataclass
class BoardGrid:
    board: str
    columns: int
    rails: bool
    corners: List[Point]                      # image px of a1, aN, jN, j1
    image_size: Optional[Tuple[int, int]] = None   # (width, height) the corners were measured on
    px_per_pitch: int = 16                    # scale of the rectified image
    _h: np.ndarray = field(init=False, repr=False)       # rectified -> image
    _h_inv: np.ndarray = field(init=False, repr=False)   # image -> rectified

    def __post_init__(self) -> None:
        import cv2

        if len(self.corners) != 4:
            raise ValueError("give 4 corners: the centres of holes a1, aN, jN, j1 (N = last column)")
        self.corners = [(float(x), float(y)) for x, y in self.corners]
        src = np.float32([self.rect_xy(h) for h in ("a1", f"a{self.columns}", f"j{self.columns}", "j1")])
        dst = np.float32(self.corners)
        self._h = cv2.getPerspectiveTransform(src, dst)
        self._h_inv = np.linalg.inv(self._h)
        a = np.asarray(self.corners)
        area = 0.5 * abs(np.dot(a[:, 0], np.roll(a[:, 1], 1)) - np.dot(a[:, 1], np.roll(a[:, 0], 1)))
        if area < 100:
            raise ValueError("the four corners are too close together or in a line")

    # ------------------------------------------------------------ building

    @classmethod
    def from_corners(cls, corners: Sequence[Point], board: str = "breadboard_half",
                     image_size: Optional[Tuple[int, int]] = None, px_per_pitch: int = 16) -> "BoardGrid":
        columns, rails = board_def(board)
        return cls(board, columns, rails, [tuple(c) for c in corners], image_size, px_per_pitch)

    def for_image(self, width: int, height: int) -> "BoardGrid":
        """The same grid for frames of another size (the page sends 640 px frames, say)."""
        if self.image_size is None or tuple(self.image_size) == (width, height):
            return self
        sx, sy = width / self.image_size[0], height / self.image_size[1]
        return BoardGrid(self.board, self.columns, self.rails, [(x * sx, y * sy) for x, y in self.corners],
                         (width, height), self.px_per_pitch)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"board": self.board, "corners": [list(c) for c in self.corners],
                               "px_per_pitch": self.px_per_pitch}
        if self.image_size:
            out["image_size"] = list(self.image_size)
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BoardGrid":
        if not isinstance(d, dict) or "corners" not in d:
            raise ValueError('board: expected {"corners": [[x, y] x4], "board": "breadboard_half"}')
        size = d.get("image_size")
        return cls.from_corners(d["corners"], d.get("board") or d.get("type") or "breadboard_half",
                                tuple(size) if size else None, int(d.get("px_per_pitch") or 16))

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BoardGrid":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------- the hole grid

    def holes(self) -> List[str]:
        rows = list(ROWS) + (list(RAIL_ROWS) if self.rails else [])
        return [f"{r}{c}" for r in rows for c in range(1, self.columns + 1)]

    def contains(self, name: str) -> bool:
        try:
            row, col = split_hole(name)
        except ValueError:
            return False
        return 1 <= col <= self.columns and (self.rails or row not in RAIL_ROWS)

    @property
    def top_y(self) -> float:
        return ROW_Y["t+"] if self.rails else 0.0

    @property
    def bottom_y(self) -> float:
        return ROW_Y["b+"] if self.rails else ROW_Y["j"]

    def rect_xy(self, name: str) -> Point:
        """Where a hole is in the rectified image (px)."""
        row, col = split_hole(name)
        p = self.px_per_pitch
        return ((MARGIN + col - 1) * p, (MARGIN + ROW_Y[row] - self.top_y) * p)

    @property
    def rect_size(self) -> Tuple[int, int]:
        p = self.px_per_pitch
        return (int(round((2 * MARGIN + self.columns - 1) * p)) + 1,
                int(round((2 * MARGIN + self.bottom_y - self.top_y) * p)) + 1)

    def rect_to_pitch(self, x: float, y: float) -> Point:
        """Rectified px -> (column, row offset) in pitches, column 1 = first column."""
        p = self.px_per_pitch
        return x / p - MARGIN + 1, y / p - MARGIN + self.top_y

    def rect_to_hole(self, x: float, y: float, max_dist: float = 0.5) -> Optional[str]:
        """The nearest hole to a rectified point, if it is within ``max_dist`` pitches."""
        col_f, row_f = self.rect_to_pitch(x, y)
        col = int(round(col_f))
        if not 1 <= col <= self.columns:
            return None
        rows = [r for r in ROW_Y if self.rails or r not in RAIL_ROWS]
        row = min(rows, key=lambda r: abs(ROW_Y[r] - row_f))
        if abs(ROW_Y[row] - row_f) > max_dist or abs(col - col_f) > max_dist:
            return None
        return f"{row}{col}"

    # ------------------------------------------------------- image <-> board

    def to_image(self, pts: Iterable[Point]) -> np.ndarray:
        """Rectified px -> camera image px."""
        a = np.asarray(list(pts), dtype=np.float64).reshape(-1, 2)
        h = np.c_[a, np.ones(len(a))] @ self._h.T
        return h[:, :2] / h[:, 2:3]

    def to_rect(self, pts: Iterable[Point]) -> np.ndarray:
        """Camera image px -> rectified px."""
        a = np.asarray(list(pts), dtype=np.float64).reshape(-1, 2)
        h = np.c_[a, np.ones(len(a))] @ self._h_inv.T
        return h[:, :2] / h[:, 2:3]

    def hole_px(self, name: str) -> Point:
        x, y = self.to_image([self.rect_xy(name)])[0]
        return float(x), float(y)

    def pixel_to_hole(self, x: float, y: float, max_dist: float = 0.5) -> Optional[str]:
        rx, ry = self.to_rect([(x, y)])[0]
        return self.rect_to_hole(rx, ry, max_dist)

    def holes_in_box(self, x0: float, y0: float, x1: float, y1: float, space: str = "image") -> List[str]:
        """Holes whose centre is inside the box (camera image px, or ``space="rect"``)."""
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        out = []
        for name in self.holes():
            x, y = self.hole_px(name) if space == "image" else self.rect_xy(name)
            if x0 <= x <= x1 and y0 <= y <= y1:
                out.append(name)
        return out

    def pitch_px(self) -> float:
        """Roughly how many camera pixels one hole pitch is (for messages and thresholds)."""
        a, b = self.hole_px("a1"), self.hole_px(f"a{self.columns}")
        return float(np.hypot(b[0] - a[0], b[1] - a[1]) / max(1, self.columns - 1))

    def rectify(self, image: np.ndarray) -> np.ndarray:
        """The board seen straight from above (rows down, columns across)."""
        import cv2

        return cv2.warpPerspective(image, self._h_inv, self.rect_size, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)

    def rect_box_to_image(self, x0: float, y0: float, x1: float, y1: float) -> List[int]:
        """A rectified box as [x0, y0, x1, y1] in camera image px (the bounding box of its corners)."""
        pts = self.to_image([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        if self.image_size:
            lo = np.maximum(lo, 0)
            hi = np.minimum(hi, np.asarray(self.image_size) - 1)
        return [int(round(v)) for v in (*lo, *hi)]


def parse_corners(text: str) -> List[Point]:
    """``"x,y x,y x,y x,y"`` or ``"x,y,x,y,x,y,x,y"`` -> four points (for --board-corners)."""
    nums = [float(v) for v in str(text).replace(";", " ").replace(",", " ").split()]
    if len(nums) != 8:
        raise ValueError("--board-corners needs 8 numbers: the image x,y of holes a1, aN, jN, j1")
    return [(nums[i], nums[i + 1]) for i in range(0, 8, 2)]


__all__ = ["BoardGrid", "parse_corners", "split_hole", "node", "board_def", "ROW_Y", "RAIL_ROWS"]
