"""Color recognition for LEGO parts: pixels -> a palette color name with a confidence.

Needs numpy only. Colors are compared in CIELAB, where distance roughly follows
how different two colors look, so "red vs. dark red" is judged like a person would.

The default palette uses Rebrickable's reference RGB values. A camera never sees
exactly those values, so for real use build the palette from your own photos with
``ColorClassifier.from_samples`` (a few clicks per color, under the real lights).

Typical use on a top-down image from ``preprocess.BoardCalibration.rectify``:

    cells = stud_cell_colors(top_down, studs_x, studs_y, px_per_stud)
    names, conf = ColorClassifier().classify_cells(cells)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Tuple

import numpy as np

LEGO_COLORS: Dict[str, str] = {
    "white": "FFFFFF",
    "black": "05131D",
    "red": "C91A09",
    "dark_red": "720E0F",
    "orange": "FE8A18",
    "yellow": "F2CD37",
    "lime": "BBE90B",
    "green": "237841",
    "blue": "0055BF",
    "dark_blue": "0A3463",
    "medium_azure": "36AEBF",
    "tan": "E4CD9E",
    "reddish_brown": "582A12",
    "light_bluish_gray": "A0A5A9",
    "dark_bluish_gray": "6C6E68",
    "bright_pink": "E4ADC8",
}


def hex_to_rgb(h: str) -> Tuple[int, int, int]:
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def default_palette() -> Dict[str, Tuple[int, int, int]]:
    """The reference LEGO palette as {name: (R, G, B)}."""
    return {n: hex_to_rgb(h) for n, h in LEGO_COLORS.items()}


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255, last axis RGB) -> CIELAB (D65). Works on any leading shape."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


@dataclass(frozen=True)
class ColorMatch:
    name: str
    confidence: float
    delta_e: float


class ColorClassifier:
    """Nearest palette color in CIELAB, with a margin-based confidence.

    Confidence is ``1 - d1/d2`` (d1, d2 = distances to the nearest and second
    nearest color): 0 when the pixel sits halfway between two colors, near 1 when
    it is clearly one of them. If even the nearest color is further than
    ``max_delta_e`` the confidence is scaled down (probably not a palette color:
    a shadow, a hand, glare).
    """

    def __init__(self, palette: Mapping[str, Tuple[int, int, int]] | None = None,
                 max_delta_e: float = 25.0) -> None:
        if palette is None:
            palette = default_palette()
        if len(palette) < 2:
            raise ValueError("palette needs at least two colors")
        self.names = list(palette)
        self._lab = rgb_to_lab(np.array([palette[n] for n in self.names], dtype=np.float64))
        self.max_delta_e = max_delta_e

    @classmethod
    def from_samples(cls, samples: Mapping[str, Iterable[Tuple[int, int, int]]],
                     bgr: bool = True, base: Optional[Mapping[str, Tuple[int, int, int]]] = None,
                     **kwargs) -> "ColorClassifier":
        """Palette from real pixels: {"red": [pixel, ...], ...}. Pixels are BGR (OpenCV order) by default.

        ``base`` (RGB, e.g. ``default_palette()``) keeps colors that have no samples,
        so a part in an unexpected color is still recognised; sampled colors replace theirs.
        """
        palette = dict(base or {})
        for name, pixels in samples.items():
            arr = np.asarray(list(pixels), dtype=np.float64).reshape(-1, 3)
            if arr.size == 0:
                raise ValueError(f"no samples for {name!r}")
            mean = arr.mean(axis=0)
            palette[name] = tuple(mean[::-1] if bgr else mean)
        return cls(palette, **kwargs)

    def _match(self, lab: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = np.linalg.norm(lab[..., None, :] - self._lab, axis=-1)
        order = np.argsort(d, axis=-1)
        d1 = np.take_along_axis(d, order[..., :1], axis=-1)[..., 0]
        d2 = np.take_along_axis(d, order[..., 1:2], axis=-1)[..., 0]
        conf = np.clip(1 - d1 / np.maximum(d2, 1e-9), 0, 1)
        conf = np.where(d1 > self.max_delta_e, conf * self.max_delta_e / np.maximum(d1, 1e-9), conf)
        return order[..., 0], conf, d1

    def classify(self, pixels: np.ndarray, bgr: bool = True) -> ColorMatch:
        """Classify a patch (any shape ending in 3) by its median color, robust to glare and stud edges."""
        arr = np.asarray(pixels, dtype=np.float64).reshape(-1, 3)
        med = np.median(arr, axis=0)
        idx, conf, d1 = self._match(rgb_to_lab(med[::-1] if bgr else med))
        return ColorMatch(self.names[int(idx)], float(conf), float(d1))

    def classify_cells(self, cells: np.ndarray, bgr: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """(rows, cols, 3) cell colors -> (names array, confidence array) of the same grid shape."""
        rgb = cells[..., ::-1] if bgr else cells
        idx, conf, _ = self._match(rgb_to_lab(rgb))
        return np.array(self.names, dtype=object)[idx], conf


def stud_cell_colors(top_down: np.ndarray, studs_x: int, studs_y: int, px_per_stud: int,
                     inset: float = 0.25) -> np.ndarray:
    """Median color of the centre of every stud cell -> (studs_y, studs_x, 3), same channel order as input.

    ``inset`` trims that fraction from each side of a cell, skipping cell borders
    where neighbouring parts, gaps and shadows bleed in.
    """
    if not 0 <= inset < 0.5:
        raise ValueError("inset must be in [0, 0.5)")
    h, w = top_down.shape[:2]
    if (w, h) != (studs_x * px_per_stud, studs_y * px_per_stud):
        raise ValueError(f"image is {w}x{h}, expected {studs_x * px_per_stud}x{studs_y * px_per_stud}")
    lo, hi = int(px_per_stud * inset), max(int(px_per_stud * inset) + 1, int(round(px_per_stud * (1 - inset))))
    cells = top_down.reshape(studs_y, px_per_stud, studs_x, px_per_stud, 3)[:, lo:hi, :, lo:hi, :]
    return np.median(cells.transpose(0, 2, 1, 3, 4).reshape(studs_y, studs_x, -1, 3), axis=2)
