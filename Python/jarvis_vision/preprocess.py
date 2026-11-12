
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]

MARKER_DICT = cv2.aruco.DICT_4X4_50
MARKER_IDS = (0, 1, 2, 3)


def load_image(frame: Any) -> np.ndarray:
    """Return a BGR uint8 image from an array, encoded bytes (an upload) or a file path."""
    if isinstance(frame, np.ndarray):
        img = frame
    elif isinstance(frame, (bytes, bytearray, memoryview)):
        img = cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
    elif isinstance(frame, (str, Path)):
        img = cv2.imread(str(frame), cv2.IMREAD_COLOR)
    else:
        raise TypeError(f"unsupported frame type: {type(frame).__name__}")
    if img is None or img.size == 0:
        raise ValueError("could not decode the frame as an image")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def resize_long_edge(img: np.ndarray, max_px: int) -> np.ndarray:
    """Shrink so the longer side is at most ``max_px``; never enlarges."""
    h, w = img.shape[:2]
    scale = max_px / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def white_balance(img: np.ndarray, reference: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
    """Remove a color cast so colors match the palette under different lights.

    ``reference`` is an (x, y, w, h) box over something known to be white or gray
    (a white card, the white border of a marker). Without it the gray-world
    assumption is used, which is skewed when one color fills the frame (a big
    green baseplate), so prefer a reference patch.
    """
    patch = img if reference is None else img[reference[1]:reference[1] + reference[3],
                                               reference[0]:reference[0] + reference[2]]
    means = patch.reshape(-1, 3).astype(np.float64).mean(axis=0)
    if np.any(means < 1):
        return img.copy()
    gains = means.mean() / means
    return np.clip(img.astype(np.float64) * gains, 0, 255).astype(np.uint8)


def equalize_contrast(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """Local contrast boost (CLAHE on lightness) for dim or uneven lighting. Hue is kept."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def sharpness(img: np.ndarray, width: int = 640) -> float:
    """Variance of the Laplacian at a fixed width; low means blurry (motion, focus)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    if w != width:
        gray = cv2.resize(gray, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def find_markers(img: np.ndarray, dictionary: int = MARKER_DICT) -> Dict[int, np.ndarray]:
    """Detect ArUco markers; returns {id: 4x2 corner array in pixels}."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary),
                                       cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}


@dataclass
class BoardCalibration:
    """Pixel <-> stud mapping for one camera position.

    ``corners_px``: image positions of grid corners (0,0), (studs_x,0),
    (studs_x,studs_y), (0,studs_y), in that order.
    """

    corners_px: Sequence[Point]
    studs_x: int
    studs_y: int
    px_per_stud: int = 20

    def __post_init__(self) -> None:
        if len(self.corners_px) != 4:
            raise ValueError("corners_px needs exactly 4 points")
        if self.studs_x < 1 or self.studs_y < 1 or self.px_per_stud < 1:
            raise ValueError("studs_x, studs_y and px_per_stud must be positive")
        src = np.asarray(self.corners_px, dtype=np.float32)
        w, h = self.rectified_size
        dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        self._to_rect = cv2.getPerspectiveTransform(src, dst)

    @property
    def rectified_size(self) -> Tuple[int, int]:
        """(width, height) of the top-down image."""
        return self.studs_x * self.px_per_stud, self.studs_y * self.px_per_stud

    def rectify(self, img: np.ndarray) -> np.ndarray:
        """Warp the photo to a top-down view of the grid (stud (i, j) at pixel (i, j) * px_per_stud)."""
        return cv2.warpPerspective(img, self._to_rect, self.rectified_size, flags=cv2.INTER_LINEAR)

    def to_grid(self, points_px: Sequence[Point]) -> np.ndarray:
        """Map image pixels to continuous stud coordinates, shape (N, 2)."""
        pts = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._to_rect).reshape(-1, 2) / self.px_per_stud

    @classmethod
    def from_markers(cls, img: np.ndarray, studs_x: int, studs_y: int, px_per_stud: int = 20,
                     ids: Sequence[int] = MARKER_IDS) -> "BoardCalibration":
        """Calibrate from four printed markers, one just outside each grid corner.

        Each marker's corner that points at the board (the one nearest the centre
        of all four markers) is taken as the grid corner, so markers do not cover studs.
        """
        found = find_markers(img)
        missing = [i for i in ids if i not in found]
        if missing:
            raise ValueError(f"markers not found: {missing} (found {sorted(found)})")
        centre = np.mean([found[i].mean(axis=0) for i in ids], axis=0)
        corners = []
        for i in ids:
            c = found[i]
            corners.append(tuple(c[np.argmin(np.linalg.norm(c - centre, axis=1))]))
        return cls(corners, studs_x, studs_y, px_per_stud)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "corners_px": [[float(x), float(y)] for x, y in self.corners_px],
            "studs_x": self.studs_x,
            "studs_y": self.studs_y,
            "px_per_stud": self.px_per_stud,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BoardCalibration":
        return cls([tuple(p) for p in d["corners_px"]], int(d["studs_x"]), int(d["studs_y"]),
                   int(d.get("px_per_stud", 20)))


class FrameGate:
    """Pick the frames worth analysing from a live video stream.

    ``update`` returns True once each time the table *settles*: no hand, motion
    below ``motion_threshold`` for ``still_frames`` frames in a row, and sharpness
    of at least ``min_sharpness``. It then stays False until something moves or a
    hand appears again, so a still table is analysed once, not every frame.

    Motion is the fraction of pixels whose brightness changed by more than
    ``pixel_delta`` since the previous frame, so a small local change (one brick,
    a fingertip) counts even though most of the frame is unchanged.

    Thresholds are starting points; tune them on real footage.
    """

    def __init__(self, motion_threshold: float = 0.002, still_frames: int = 5,
                 min_sharpness: float = 20.0, width: int = 160, pixel_delta: int = 25) -> None:
        if still_frames < 1:
            raise ValueError("still_frames must be >= 1")
        self.motion_threshold = motion_threshold
        self.pixel_delta = pixel_delta
        self.still_frames = still_frames
        self.min_sharpness = min_sharpness
        self.width = width
        self._prev: Optional[np.ndarray] = None
        self._still = 0
        self._armed = True
        self.last_motion: float = float("inf")
        self.last_sharpness: float = 0.0

    def _small(self, img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        h, w = gray.shape[:2]
        gray = cv2.resize(gray, (self.width, max(1, round(h * self.width / w))), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def disarm(self) -> None:
        """Do not emit again until something moves or a hand appears (e.g. right after asking someone to act)."""
        self._still = 0
        self._armed = False

    def update(self, img: np.ndarray, hand_present: bool = False) -> bool:
        small = self._small(img)
        if self._prev is None or self._prev.shape != small.shape:
            self.last_motion = float("inf")
        else:
            self.last_motion = float((cv2.absdiff(small, self._prev) > self.pixel_delta).mean())
        self._prev = small

        if hand_present or self.last_motion > self.motion_threshold:
            self._still = 0
            self._armed = True
            return False
        self._still += 1
        if not self._armed or self._still < self.still_frames:
            return False
        self.last_sharpness = sharpness(img)
        if self.last_sharpness < self.min_sharpness:
            return False
        self._armed = False
        return True


def prepare(frame: Any, calibration: BoardCalibration,
            reference: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
    """The standard chain: decode, white-balance against ``reference`` if given, warp to the stud grid."""
    img = load_image(frame)
    if reference is not None:
        img = white_balance(img, reference)
    return calibration.rectify(img)


def marker_sheet(studs_x: int, studs_y: int, px_per_stud: int = 20, marker_px: int = 120,
                 margin_px: int = 40) -> np.ndarray:
    """Printable sheet: an empty grid area with markers 0-3 just outside its corners.

    Print it, put the baseplate on the grid area, and ``BoardCalibration.from_markers``
    finds the corners. Keep the printout flat and the scale 100%.
    """
    gw, gh = studs_x * px_per_stud, studs_y * px_per_stud
    off = margin_px + marker_px
    sheet = np.full((gh + 2 * off, gw + 2 * off), 255, dtype=np.uint8)
    cv2.rectangle(sheet, (off, off), (off + gw, off + gh), 0, 1)
    dictionary = cv2.aruco.getPredefinedDictionary(MARKER_DICT)
    positions: List[Point] = [
        (off - marker_px, off - marker_px), (off + gw, off - marker_px),
        (off + gw, off + gh), (off - marker_px, off + gh),
    ]
    for mid, (x, y) in zip(MARKER_IDS, positions):
        sheet[int(y):int(y) + marker_px, int(x):int(x) + marker_px] = \
            cv2.aruco.generateImageMarker(dictionary, mid, marker_px)
    return sheet


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    import json
    import sys

    ap = argparse.ArgumentParser(description="Board calibration helpers.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet", help="write a printable marker sheet for a baseplate")
    s.add_argument("out", help="output image, e.g. sheet.png")
    c = sub.add_parser("calibrate", help="find the markers in a photo and save the calibration")
    c.add_argument("photo")
    c.add_argument("out", help="output JSON, e.g. calibration.json")
    c.add_argument("--rectified", help="also save the top-down image here, to check it by eye")
    for p in (s, c):
        p.add_argument("--studs-x", type=int, required=True)
        p.add_argument("--studs-y", type=int, required=True)
        p.add_argument("--px-per-stud", type=int, default=20)
    args = ap.parse_args(argv)

    if args.cmd == "sheet":
        cv2.imwrite(args.out, marker_sheet(args.studs_x, args.studs_y, args.px_per_stud))
        print(f"Wrote {args.out}. Print at 100% scale; the grid area is where the baseplate goes.")
        return 0
    try:
        img = load_image(args.photo)
        cal = BoardCalibration.from_markers(img, args.studs_x, args.studs_y, args.px_per_stud)
    except (ValueError, TypeError) as exc:
        print(f"Calibration failed: {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_text(json.dumps(cal.to_dict(), indent=2))
    if args.rectified:
        cv2.imwrite(args.rectified, cal.rectify(img))
    print(f"Wrote {args.out}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
