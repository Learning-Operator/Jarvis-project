"""The shots of a capture session: each step done right, then deliberate mistakes and their undo.

``plan_shots(build)`` lists what to put on the table for every photo and what the photo should be
labeled. Labels come from ``verify`` run on the scene the shot asks for, so a shot's label is
exactly what the checker should answer if the detector saw the table perfectly.

Mistakes (each only where it means something, and only if the moved part stays on the plate and
off the other parts):

  wrong_color   a part of the step in a color the build does not use      (wrong_attribute)
  remove        a part of an earlier step taken away                      (missing_item)
  early         a part of the next step placed already                    (extra_item)
  rotate        a part of the step turned 90 degrees in place            (not for square parts)
  shift         a part of the step one stud off                           (a misplaced part)

Every mistake is followed by an ``_undone`` shot that puts the table back.

The real module was never committed (only ``capture.py`` and its tests were); this one is
rebuilt from what those two use.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, List, Optional, Sequence, Tuple

from .geometry import box_of
from .models import BuildSpec, Entity, SceneState
from .verifier import verify

MISTAKES: Tuple[str, ...] = ("wrong_color", "remove", "early", "rotate", "shift")
# A color name no build uses. The color detector sees whatever brick is used for it (any color
# missing from the build); the label only needs "not the expected color".
OTHER_COLOR = "other"

_SHIFTS = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass(frozen=True)
class Case:
    """One label of a shot: the answer expected when checking ``step`` against the photo."""

    step: int
    status: str
    error_types: List[str]
    suffix: str = ""


@dataclass(frozen=True)
class Shot:
    shot_id: str
    instruction: str
    scene: List[Entity]
    cases: List[Case] = field(default_factory=list)
    collect_colors: bool = False   # the scene is exactly the build, so its colors can be sampled


def footprint(e: Entity) -> Optional[Tuple[int, int, int, int]]:
    """(x, y, width along x, depth along y) in studs, or None for parts without geometry."""
    b = box_of(e)
    return None if b is None else (b.x0, b.y0, b.dx, b.dy)


def _label(scene: List[Entity], build: BuildSpec, step: int, suffix: str = "") -> Case:
    r = verify(SceneState(0.0, list(scene)), build, step)
    return Case(step, r.status.value, sorted(e.error_type.value for e in r.errors), suffix)


def _fits(e: Entity, others: Iterable[Entity], bounds: Optional[Tuple[int, int]]) -> bool:
    b = box_of(e)
    if b is None:
        return False
    if b.x0 < 0 or b.y0 < 0:
        return False
    if bounds is not None and (b.x1 > bounds[0] or b.y1 > bounds[1]):
        return False
    return not any((o := box_of(x)) is not None and b.collides(o) for x in others)


def _name(e: Entity) -> str:
    color = e.attributes.get("color")
    return f"{color} {e.kind}" if color else e.kind


def _mistake(kind: str, build: BuildSpec, k: int, done: List[Entity],
             bounds: Optional[Tuple[int, int]]) -> Optional[Tuple[List[Entity], str]]:
    """The scene and instruction for mistake ``kind`` at step ``k``; None where it does not apply."""
    steps = build.steps
    here = list(steps[k - 1].adds)
    if not here and kind != "remove" and kind != "early":
        return None
    if kind == "wrong_color":
        part = here[0]
        if "color" not in part.attributes:
            return None
        swapped = replace(part, attributes={**part.attributes, "color": OTHER_COLOR})
        return ([swapped if e is part else e for e in done],
                f"Use a {part.kind} in a color this build does not use instead of the {_name(part)}.")
    if kind == "remove":
        if k < 2 or not steps[k - 2].adds:
            return None
        part = steps[k - 2].adds[0]
        return [e for e in done if e is not part], f"Take the {_name(part)} from step {k - 1} away."
    if kind == "early":
        if k >= len(steps) or not steps[k].adds:
            return None
        part = steps[k].adds[0]
        if not _fits(part, done, bounds):
            return None
        return done + [part], f"Also place the {_name(part)} from step {k + 1} now."
    if kind == "rotate":
        for part in here:
            b = box_of(part)
            if b is None or b.dx == b.dy:
                continue
            turned = replace(part, orientation=((part.orientation or 0) + 90) % 360)
            if _fits(turned, [e for e in done if e is not part], bounds):
                return ([turned if e is part else e for e in done], f"Turn the {_name(part)} 90 degrees in place.")
        return None
    if kind == "shift":
        part = here[0]
        rest = [e for e in done if e is not part]
        for dx, dy in _SHIFTS:
            loc = (part.location[0] + dx, part.location[1] + dy) + tuple(part.location[2:])
            moved = replace(part, location=loc)
            if _fits(moved, rest, bounds):
                return [moved if e is part else e for e in done], f"Move the {_name(part)} one stud off its place."
        return None
    raise ValueError(f"unknown mistake {kind!r}; use {', '.join(MISTAKES)}")


def plan_shots(build: BuildSpec, mistakes: Sequence[str] = MISTAKES,
               bounds: Optional[Tuple[int, int]] = None) -> List[Shot]:
    """Every photo of a session, in order. ``bounds``: the baseplate size in studs (x, y)."""
    unknown = [m for m in mistakes if m not in MISTAKES]
    if unknown:
        raise ValueError(f"unknown mistake {unknown[0]!r}; use {', '.join(MISTAKES)}")
    shots: List[Shot] = []
    if build.steps:
        first = build.steps[0].index
        shots.append(Shot("s0_empty", "Clear the baseplate.", [], [_label([], build, first)], collect_colors=True))
    done: List[Entity] = []
    for k, step in enumerate(build.steps, start=1):
        done = done + list(step.adds)
        sid = step.index
        cases = [_label(done, build, sid)]
        if k < len(build.steps):
            cases.append(_label(done, build, build.steps[k].index, "_next"))
        text = step.instruction or ", ".join(_name(e) for e in step.adds)
        shots.append(Shot(f"s{k}_correct", f"Step {k}: {text}", list(done), cases, collect_colors=True))
        for kind in mistakes:
            made = _mistake(kind, build, k, done, bounds)
            if made is None:
                continue
            scene, instruction = made
            shots.append(Shot(f"s{k}_{kind}", instruction, scene, [_label(scene, build, sid)]))
            shots.append(Shot(f"s{k}_{kind}_undone", "Put it back as in the build.", list(done),
                              [_label(done, build, sid)]))
    return shots
