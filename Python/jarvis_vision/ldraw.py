"""LEGO ground truth: turn an LDraw model file into a BuildSpec.

LDraw (.ldr single file, .mpd multi-file) is the open, machine-readable format that
LEGO CAD tools use. It records every part with an exact position, rotation and color,
and "0 STEP" lines mark the build steps. That makes it a far better source of ground
truth than instruction-manual images. Most LEGO CAD programs can export it, and the
LDraw Official Model Repository publishes official sets in this format (CC BY 4.0).

    python3 -m jarvis_vision.ldraw MODEL.ldr --out build.json
    python3 -m jarvis_vision.ldraw MODEL.mpd --id my_set --ignore 3811

Conventions (LDraw units: 1 stud = 20 LDU wide, 1 plate = 8 LDU tall, 1 brick = 24):
  * location = [x, y, layer]. x, y are stud coordinates of the part's lowest-x,
    lowest-y stud, measured from the model's own lowest corner (so the lowest part
    sits at 0, 0). layer is height above the lowest part's bottom, in PLATES
    (a brick is 3). Match the baseplate/fiducial origin when comparing with photos.
  * orientation = angle of the part's long side, from +x toward +y: 0, 90, 180, 270.
  * kind = "<family>_<short>x<long>" (brick_2x4, plate_1x2, tile_2x2).

Supported (v1, on purpose): upright, axis-aligned parts from the table below.
Sub-models in an .mpd are expanded in place, inside the parent's step; their own
internal steps are ignored. Anything unsupported (tilted or flipped parts, parts not
in the table) raises LDrawError with the line number, instead of guessing, because
a wrong ground truth silently breaks every check built on it.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .models import BuildSpec, Entity, StepSpec

STUD = 20       # LDU per stud
PLATE = 8       # LDU per plate height
TOL = 1e-3
OFF_GRID = 0.05  # warn if a position is more than this far from a whole stud / plate


class LDrawError(ValueError):
    """The file is invalid, or uses something this adapter does not support yet."""


# part number -> (family, short side, long side) in studs. Long side runs along x
# when the part is placed with the identity matrix.
PART_TABLE: Dict[str, Tuple[str, int, int]] = {
    "3005": ("brick", 1, 1), "3004": ("brick", 1, 2), "3622": ("brick", 1, 3),
    "3010": ("brick", 1, 4), "3009": ("brick", 1, 6), "3008": ("brick", 1, 8),
    "3003": ("brick", 2, 2), "3002": ("brick", 2, 3), "3001": ("brick", 2, 4),
    "2456": ("brick", 2, 6), "3007": ("brick", 2, 8),
    "3024": ("plate", 1, 1), "3023": ("plate", 1, 2), "3623": ("plate", 1, 3),
    "3710": ("plate", 1, 4), "3666": ("plate", 1, 6), "3460": ("plate", 1, 8),
    "3022": ("plate", 2, 2), "3021": ("plate", 2, 3), "3020": ("plate", 2, 4),
    "3795": ("plate", 2, 6), "3034": ("plate", 2, 8), "3031": ("plate", 4, 4),
    "3032": ("plate", 4, 6), "3035": ("plate", 4, 8),
    "3070": ("tile", 1, 1), "3069": ("tile", 1, 2), "3068": ("tile", 2, 2),
}
HEIGHT_LDU = {"brick": 24, "plate": 8, "tile": 8}

COLORS = {
    0: "black", 1: "blue", 2: "green", 4: "red", 5: "dark_pink", 6: "brown",
    7: "light_gray", 8: "dark_gray", 9: "light_blue", 10: "bright_green", 13: "pink",
    14: "yellow", 15: "white", 19: "tan", 25: "orange", 26: "magenta", 27: "lime",
    70: "reddish_brown", 71: "light_bluish_gray", 72: "dark_bluish_gray",
    272: "dark_blue", 288: "dark_green", 320: "dark_red",
}

_META = {"STEP", "FILE", "NOFILE", "BFC", "NAME:", "AUTHOR:", "ROTSTEP", "SAVE", "CLEAR",
         "PAUSE", "WRITE", "PRINT", "BUFEXCHG"}

Matrix = Tuple[float, ...]  # 9 values, row-major (a b c d e f g h i)
Vec = Tuple[float, float, float]


@dataclass
class _Part:
    name: str
    color: int
    pos: Vec
    m: Matrix
    line: int


def _matmul(p: Matrix, c: Matrix) -> Matrix:
    return tuple(
        sum(p[3 * r + k] * c[3 * k + col] for k in range(3))
        for r in range(3) for col in range(3)
    )


def _apply(m: Matrix, v: Vec) -> Vec:
    return tuple(sum(m[3 * r + k] * v[k] for k in range(3)) for r in range(3))  # type: ignore


def _parse_ref(tok: Sequence[str], line: int) -> _Part:
    if len(tok) < 15:
        raise LDrawError(f"line {line}: a part line needs 15 fields, found {len(tok)}")
    try:
        color = int(tok[1])
        nums = [float(t) for t in tok[2:14]]
    except ValueError:
        raise LDrawError(f"line {line}: bad number in part line") from None
    return _Part(" ".join(tok[14:]).lower(), color, (nums[0], nums[1], nums[2]),
                 tuple(nums[3:12]), line)


def _split_files(text: str) -> Tuple[Dict[str, List[Tuple[int, str]]], List[str]]:
    files: Dict[str, List[Tuple[int, str]]] = {}
    order: List[str] = []
    current: Optional[str] = None
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        tok = line.split()
        if tok[0] == "0" and len(tok) > 1 and tok[1].upper() == "FILE":
            current = " ".join(tok[2:]).lower() or f"file{len(order) + 1}"
            files[current] = []
            order.append(current)
            continue
        if tok[0] == "0" and len(tok) > 1 and tok[1].upper() == "NOFILE":
            current = None
            continue
        if current is None:
            if order:      # content after NOFILE is not part of any model
                continue
            current = "main"
            files[current] = []
            order.append(current)
        files[current].append((n, line))
    return files, order


def _resolve(files, ref: _Part, stack: Tuple[str, ...]) -> List[_Part]:
    """Expand a reference to a leaf list of parts, in the reference's own frame."""
    if ref.name not in files:
        return [ref]
    if ref.name in stack:
        raise LDrawError(f"line {ref.line}: sub-model {ref.name!r} contains itself")
    out: List[_Part] = []
    for n, line in files[ref.name]:
        tok = line.split()
        if tok[0] != "1":
            continue
        for leaf in _resolve(files, _parse_ref(tok, n), stack + (ref.name,)):
            out.append(_Part(
                leaf.name,
                ref.color if leaf.color == 16 else leaf.color,
                tuple(a + b for a, b in zip(_apply(ref.m, leaf.pos), ref.pos)),  # type: ignore
                _matmul(ref.m, leaf.m),
                leaf.line,
            ))
    return out


def _part_key(name: str) -> str:
    base = re.split(r"[\\/]", name.lower())[-1]
    m = re.match(r"\d+", base)
    return m.group(0) if m else base


def _title(lines: List[Tuple[int, str]]) -> Optional[str]:
    """LDraw convention: the first plain '0 <text>' comment line is the model title."""
    meta = {m.rstrip(":") for m in _META}
    for _, line in lines:
        tok = line.split(maxsplit=2)
        if tok[0] != "0":
            return None
        if len(tok) > 1 and not tok[1].startswith("!") and tok[1].upper().rstrip(":") not in meta:
            return line[1:].strip()
    return None


def _snap(v: float, line: int) -> int:
    for t in (-1, 0, 1):
        if abs(v - t) < TOL:
            return t
    raise LDrawError(f"line {line}: part is rotated by something other than a multiple of 90 degrees")


def _orientation(part: _Part) -> int:
    a, b, c, d, e, f, g, h, i = part.m
    if abs(e - 1) > TOL or any(abs(v) > TOL for v in (b, d, f, h)):
        raise LDrawError(f"line {part.line}: part {part.name!r} is tilted or upside down (unsupported)")
    a, c, g, i = (_snap(v, part.line) for v in (a, c, g, i))
    if a * i - c * g != 1:
        raise LDrawError(f"line {part.line}: part {part.name!r} is mirrored (unsupported)")
    return {(1, 0): 0, (0, 1): 90, (-1, 0): 180, (0, -1): 270}[(a, g)]


def convert_ldraw(
    text: str,
    build_id: Optional[str] = None,
    ignore_parts: Iterable[str] = (),
    warnings: Optional[List[str]] = None,
) -> BuildSpec:
    """Convert LDraw text (.ldr or .mpd) to a LEGO BuildSpec."""
    warn = warnings if warnings is not None else []
    ignore = {_part_key(p) for p in ignore_parts}
    files, order = _split_files(text)
    if not order:
        raise LDrawError("the file is empty")
    main = order[0]

    steps: List[List[_Part]] = [[]]
    for n, line in files[main]:
        tok = line.split()
        if tok[0] == "0":
            if len(tok) > 1 and tok[1].upper() == "STEP":
                steps.append([])
        elif tok[0] == "1":
            steps[-1].extend(_resolve(files, _parse_ref(tok, n), (main,)))
    steps = [s for s in steps if s]
    steps = [[p for p in s if _part_key(p.name) not in ignore] for s in steps]
    steps = [s for s in steps if s]
    if not steps:
        raise LDrawError("the model contains no parts")

    raw = []   # (step_index, kind, color, orientation, sx, sz, bottom_ldu)
    for si, parts in enumerate(steps, 1):
        for p in parts:
            key = _part_key(p.name)
            if key not in PART_TABLE:
                raise LDrawError(
                    f"line {p.line}: part {p.name!r} is not supported yet "
                    f"(use --ignore {key} to leave it out, e.g. a baseplate)"
                )
            family, short, long_ = PART_TABLE[key]
            orient = _orientation(p)
            ex, ez = (long_, short) if orient in (0, 180) else (short, long_)
            sx = (p.pos[0] - ex * STUD / 2) / STUD
            sz = (p.pos[2] - ez * STUD / 2) / STUD
            raw.append((si, f"{family}_{short}x{long_}", p.color, orient, sx, sz,
                        p.pos[1] + HEIGHT_LDU[family], p.line))

    ground = max(r[6] for r in raw)           # LDraw y points down: biggest y = lowest
    # A whole model may sit on a grid shifted by a fixed fraction of a stud (the model's
    # origin need not be a stud corner). Use the most common fraction as the shift so a
    # consistent shift is not mistaken for off-grid parts.
    def _shift(values):
        fracs = Counter(round(v - math.floor(v), 2) for v in values)
        return fracs.most_common(1)[0][0]

    off_x, off_z = _shift([r[4] for r in raw]), _shift([r[5] for r in raw])
    grid = []
    for si, kind, color, orient, sx, sz, bottom, line in raw:
        sx, sz = sx - off_x, sz - off_z
        gx, gz, gl = round(sx), round(sz), (ground - bottom) / PLATE
        if abs(sx - gx) > OFF_GRID or abs(sz - gz) > OFF_GRID or abs(gl - round(gl)) > OFF_GRID:
            warn.append(f"line {line}: {kind} is not on the stud/plate grid; rounded")
        grid.append((si, kind, color, orient, gx, gz, int(round(gl))))
    min_x, min_z = min(g[4] for g in grid), min(g[5] for g in grid)

    spec_steps: List[StepSpec] = []
    for si in range(1, len(steps) + 1):
        adds = [
            Entity(kind=kind, location=(gx - min_x, gz - min_z, layer),
                   attributes={"color": COLORS.get(color, f"ldraw_{color}")},
                   orientation=orient)
            for (s, kind, color, orient, gx, gz, layer) in grid if s == si
        ]
        counts = Counter(f"{e.attributes['color']} {e.kind}" for e in adds)
        what = ", ".join(f"{n} x {t}" if n > 1 else t for t, n in counts.items())
        spec_steps.append(StepSpec(index=si, instruction=f"Add {what}.", adds=adds))

    title = _title(files[main])
    bid = build_id or re.sub(r"[^A-Za-z0-9_-]+", "_", (title or "ldraw_model")).strip("_") or "ldraw_model"
    return BuildSpec(build_id=bid, name=title or bid, steps=spec_steps, domain="lego")


def convert_file(path: str, build_id: Optional[str] = None, ignore_parts: Iterable[str] = (),
                 warnings: Optional[List[str]] = None) -> BuildSpec:
    p = Path(path)
    return convert_ldraw(p.read_text(errors="replace"), build_id or re.sub(r"[^A-Za-z0-9_-]+", "_", p.stem),
                         ignore_parts, warnings)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Convert an LDraw file into a JARVIS build spec.")
    ap.add_argument("model", help=".ldr or .mpd file")
    ap.add_argument("--out", help="write the build spec JSON here")
    ap.add_argument("--id", dest="build_id", help="build_id to use (default: file name)")
    ap.add_argument("--ignore", action="append", default=[], metavar="PART",
                    help="leave out a part number, e.g. a baseplate (repeatable)")
    args = ap.parse_args(argv)
    warnings: List[str] = []
    try:
        build = convert_file(args.model, args.build_id, args.ignore, warnings)
    except (OSError, LDrawError) as exc:
        print(f"Could not convert: {exc}", file=sys.stderr)
        return 2
    total = sum(len(s.adds) for s in build.steps)
    print(f"{build.name}: {len(build.steps)} step(s), {total} part(s), build_id={build.build_id}")
    for s in build.steps:
        print(f"  Step {s.index}: {s.instruction}")
    for w in warnings:
        print(f"  warning: {w}", file=sys.stderr)
    if args.out:
        Path(args.out).write_text(json.dumps(build.to_dict(), indent=2) + "\n")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
