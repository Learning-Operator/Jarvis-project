"""Where a LEGO part sits in space, for checking and drawing.

Convention (same as the LDraw converter writes):
  location = (x, y, layer): x and y are the part's lowest corner in studs,
             layer is the height of its underside above the baseplate in plate units.
  orientation 0 or 180: the long side runs along x; 90 or 270: along y.
  heights in plate units: brick 3, plate 1, tile 1.
Only plain rectangular bricks, plates and tiles have geometry. Anything else
(slopes, technic, wedges) returns None and is skipped by checks and viewers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .models import Entity

HEIGHT = {"brick": 3, "plate": 1, "tile": 1}
_KIND = re.compile(r"^(brick|plate|tile)_(\d+)x(\d+)$")


@dataclass(frozen=True)
class Box:
    family: str
    x0: int
    y0: int
    z0: int          # underside, plate units
    dx: int          # size in studs along x
    dy: int          # size in studs along y
    dz: int          # height in plate units

    @property
    def x1(self) -> int: return self.x0 + self.dx
    @property
    def y1(self) -> int: return self.y0 + self.dy
    @property
    def z1(self) -> int: return self.z0 + self.dz

    def footprint_overlap(self, other: "Box") -> int:
        """Number of studs the two footprints share."""
        w = min(self.x1, other.x1) - max(self.x0, other.x0)
        d = min(self.y1, other.y1) - max(self.y0, other.y0)
        return w * d if w > 0 and d > 0 else 0

    def collides(self, other: "Box") -> bool:
        return self.footprint_overlap(other) > 0 and min(self.z1, other.z1) > max(self.z0, other.z0)


def box_of(e: Entity) -> Optional[Box]:
    m = _KIND.match(e.kind)
    if not m or len(e.location) < 3:
        return None
    short, long_ = sorted((int(m.group(2)), int(m.group(3))))
    along_x = ((e.orientation or 0) % 180) == 0
    dx, dy = (long_, short) if along_x else (short, long_)
    x, y, z = (int(round(v)) for v in e.location[:3])
    return Box(m.group(1), x, y, z, dx, dy, HEIGHT[m.group(1)])
