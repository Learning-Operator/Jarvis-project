"""Domain rules: the only place that knows what a task's world is like.

The core (models, verifier, smoothing, evaluation) is domain-neutral. It compares
*entities* (a kind, some attributes, a location, an orientation) and asks a Domain
three questions:

  * are two locations "the same place"?
  * are two orientations "the same look" for this kind of entity?
  * how far apart are two locations (used to pair up near-misses)?

LEGO is the first domain. A new task (a breadboard, a recipe, furniture) adds a
Domain here plus a way to produce build specs and scenes; the core does not change.
"""
from __future__ import annotations

import re
from typing import Dict, Optional, Sequence

from .models import Entity


class Domain:
    """Generic rules: exact location match, orientation compared modulo 360."""

    name = "generic"
    location_tolerance = 0.0

    def same_location(self, a: Sequence[float], b: Sequence[float]) -> bool:
        return len(a) == len(b) and all(abs(x - y) <= self.location_tolerance for x, y in zip(a, b))

    def orientation_equivalent(self, kind: str, a: Optional[float], b: Optional[float]) -> bool:
        if a is None or b is None:  # unconstrained: the spec does not care
            return True
        return (a - b) % 360 == 0

    def distance(self, a: Sequence[float], b: Sequence[float]) -> float:
        return sum(abs(x - y) for x, y in zip(a, b))


_DIMS = re.compile(r"(\d+)x(\d+)$")


def rotation_equivalent(kind: str, r1: Optional[float], r2: Optional[float]) -> bool:
    """LEGO: square pieces (2x2) look identical under any 90 degree turn,
    rectangular ones (2x4) under 180. Unparseable kinds need an exact match."""
    if r1 is None or r2 is None:
        return True
    r1, r2 = r1 % 360, r2 % 360
    m = _DIMS.search(kind)
    if not m:
        return r1 == r2
    w, h = int(m.group(1)), int(m.group(2))
    if w == h:
        return True
    return (r1 - r2) % 180 == 0


class LegoDomain(Domain):
    """Location is (x, y, layer): x, y in studs, layer = height above the baseplate in
    plate units (a brick is 3 plates). Orientation is the rotation of the long side in degrees."""

    name = "lego"

    def orientation_equivalent(self, kind, a, b):
        return rotation_equivalent(kind, a, b)

    def distance(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1]) + 2 * abs(a[2] - b[2])


class BreadboardDomain(Domain):
    """Location is (column, row) of a hole on a solderless breadboard; exact match only."""

    name = "breadboard"


class AnythingDomain(Domain):
    """Open-ended tools and parts: locations carry no meaning, so any two match."""

    name = "anything"

    def same_location(self, a, b):
        return True


class SolidsDomain(Domain):
    """Free 3D placement in centimetres (x, y, z); locations within a centimetre count as the same place."""

    name = "objects3d"
    location_tolerance = 1.0


DOMAINS: Dict[str, Domain] = {"objects3d": SolidsDomain(), "generic": Domain(), "lego": LegoDomain(), "breadboard": BreadboardDomain(),
                              "anything": AnythingDomain()}


def get_domain(name: str) -> Domain:
    try:
        return DOMAINS[name]
    except KeyError:
        raise ValueError(f"unknown domain {name!r}; known: {sorted(DOMAINS)}") from None


def lego_piece(piece_type: str, color: str, x: int, y: int, layer: int = 0,
               rotation: int = 0, confidence: float = 1.0) -> Entity:
    """Convenience constructor for a LEGO entity."""
    return Entity(kind=piece_type, location=(x, y, layer), attributes={"color": color},
                  orientation=rotation % 360, confidence=confidence)
