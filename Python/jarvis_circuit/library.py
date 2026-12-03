"""The component library and breadboard topology: what parts exist, their pins, and how a board joins holes.

Parts are data (``library/components.json``), never invented by a model: a generator picks a part
by id and names its pins, and code knows the rest (leg spacing, polarity, which pins are joined
inside the part, electrical limits). Add a part by adding an entry there.

    lib = default_library()
    led = lib.part("led")
    led.pin("long").name            # "anode" (aliases are case-insensitive)

Breadboard holes are named as printed on the board: a row letter and a column number ("a10", "j3").
Rails are "t+5", "t-5" (top plus / minus rail at column 5) and "b+5", "b-5" (bottom). Within one
column rows a-e are joined, and rows f-j are joined; each rail is joined along its whole length.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

LIBRARY_DIR = Path(__file__).resolve().parent / "library"
ROWS = "abcdefghij"
TOP_ROWS, BOTTOM_ROWS = "abcde", "fghij"
RAILS = ("t+", "t-", "b+", "b-")
MOUNTS = ("offboard", "inline", "straddle")
ROLES = ("gpio", "power_out", "power_in", "ground", "passive", "anode", "cathode", "plus", "minus", "switch",
         "signal_in", "signal_out", "signal", "i2c_sda", "i2c_scl", "base", "emitter", "collector", "nc")


class CircuitFormatError(ValueError):
    """The data does not describe a valid circuit. The message says where."""


# ------------------------------------------------------------------ values

_PREFIX = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "k": 1e3, "K": 1e3, "M": 1e6, "": 1.0}
_VALUE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([pnuµmkKM]?)\s*([0-9]*)\s*(ohms?|Ω|r|R|f|F|v|V)?\s*$")
_UNIT_SYMBOL = {"ohm": "Ω", "F": "F", "V": "V"}


def parse_value(text: Any, where: str = "") -> float:
    """'220', '220 ohm', '4.7k', '4k7', '10uF', '1M' -> a float in base units."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        if not math.isfinite(text) or text < 0:
            raise CircuitFormatError(f"{where}: expected a positive value")
        return float(text)
    if not isinstance(text, str):
        raise CircuitFormatError(f"{where}: expected a value such as \"220\" or \"4.7k\"")
    m = _VALUE.match(text.replace(",", ""))
    if not m:
        raise CircuitFormatError(f"{where}: cannot read {text!r} as a value (use e.g. \"220\", \"4.7k\", \"10uF\")")
    number, prefix, tail, _ = m.groups()
    value = float(number + ("." + tail if tail else "")) if tail else float(number)
    return value * _PREFIX[prefix]


def format_value(value: float, unit: str) -> str:
    """220 -> '220 Ω', 4700 -> '4.7 kΩ', 1e-7 (F) -> '100 nF'."""
    symbol = _UNIT_SYMBOL.get(unit, unit)
    if value == 0:
        return f"0 {symbol}"
    for prefix, scale in (("M", 1e6), ("k", 1e3), ("", 1.0), ("m", 1e-3), ("µ", 1e-6), ("n", 1e-9), ("p", 1e-12)):
        if abs(value) >= scale * 0.999:
            num = value / scale
            text = f"{num:.3g}"
            return f"{text} {prefix}{symbol}"
    return f"{value:g} {symbol}"


# ------------------------------------------------------------------- parts

@dataclass(frozen=True)
class PinDef:
    name: str
    role: str
    caps: Tuple[str, ...] = ()
    aliases: Tuple[str, ...] = ()
    optional: bool = False
    voltage: Any = None              # power_out: volts, or "param:<name>"
    max_ma: Optional[float] = None   # power_out: what the source can give
    supply_v: Optional[Tuple[float, float]] = None   # power_in: allowed range
    logic_v: Optional[float] = None  # signal_out: the voltage it drives high
    analog: bool = False

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"name": self.name, "role": self.role}
        for key in ("caps", "aliases"):
            if getattr(self, key):
                out[key] = list(getattr(self, key))
        for key in ("voltage", "max_ma", "logic_v"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        if self.supply_v:
            out["supply_v"] = list(self.supply_v)
        if self.optional:
            out["optional"] = True
        return out


@dataclass
class PartDef:
    id: str
    name: str
    category: str
    mount: str
    pins: List[PinDef]
    label: str = ""
    params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    internal: List[List[str]] = field(default_factory=list)       # pins joined inside the part
    electrical: Dict[str, Any] = field(default_factory=dict)
    polarized: bool = False
    symmetric: bool = False
    span: Optional[Tuple[int, int]] = None        # 2-leg inline parts: allowed column distance
    preferred_span: Optional[int] = None
    offsets: Optional[List[int]] = None           # multi-leg inline parts: column of each leg
    straddle: Optional[Dict[str, Any]] = None     # parts across the centre gap
    visual: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        self._by_name: Dict[str, PinDef] = {}
        for p in self.pins:
            for key in (p.name, *p.aliases):
                self._by_name.setdefault(key.lower(), p)

    def pin(self, name: Any) -> Optional[PinDef]:
        return self._by_name.get(str(name).strip().lower())

    def pin_names(self) -> List[str]:
        return [p.name for p in self.pins]

    @property
    def onboard(self) -> bool:
        return self.mount != "offboard"

    @property
    def is_source(self) -> bool:
        return bool(self.electrical.get("source"))

    def leg_layout(self, span: Optional[int] = None) -> List[Tuple[str, int, str]]:
        """(pin, column offset, side) for each leg: side is "same" for inline legs (one row), or
        "top" / "bottom" for a part across the centre gap."""
        if self.mount == "straddle":
            s = self.straddle or {}
            offs = s.get("col_offsets") or list(range(len(s.get("top", []))))
            return [(p, offs[i], "top") for i, p in enumerate(s.get("top", []))] + \
                   [(p, offs[i], "bottom") for i, p in enumerate(s.get("bottom", []))]
        if self.mount == "inline":
            if self.offsets is not None:
                return [(p.name, o, "same") for p, o in zip(self.pins, self.offsets)]
            span = span if span is not None else (self.preferred_span or 1)
            return [(self.pins[0].name, 0, "same"), (self.pins[1].name, span, "same")]
        return []

    def summary_line(self) -> str:
        """One line for a model's prompt: id, name, pins and the parameters it takes."""
        pins = ", ".join(p.name + (f" ({'/'.join(p.aliases[:2])})" if p.aliases and p.role not in ("gpio",) else "")
                         for p in self.pins if p.role != "nc")
        params = ", ".join(f"{k}{' (required)' if v.get('required') else ''}" for k, v in self.params.items())
        extra = f"; params: {params}" if params else ""
        note = f" Note: {self.notes}" if self.notes else ""
        return f"- {self.id}: {self.name}. Pins: {pins}{extra}.{note}"


def _pin(d: Dict[str, Any], where: str) -> PinDef:
    role = d.get("role")
    if role not in ROLES:
        raise CircuitFormatError(f"{where}role: unknown role {role!r}")
    sv = d.get("supply_v")
    return PinDef(name=str(d["name"]), role=role, caps=tuple(d.get("caps") or ()), aliases=tuple(d.get("aliases") or ()),
                  optional=bool(d.get("optional")), voltage=d.get("voltage"), max_ma=d.get("max_ma"),
                  supply_v=(float(sv[0]), float(sv[1])) if sv else None, logic_v=d.get("logic_v"),
                  analog=bool(d.get("analog")))


def _part(pid: str, d: Dict[str, Any]) -> PartDef:
    where = f"library {pid}."
    if d.get("mount") not in MOUNTS:
        raise CircuitFormatError(f"{where}mount: must be one of {MOUNTS}")
    span = d.get("span")
    return PartDef(
        id=pid, name=d.get("name", pid), category=d.get("category", "other"), mount=d["mount"],
        pins=[_pin(p, f"{where}pins[{i}].") for i, p in enumerate(d.get("pins") or [])],
        label=d.get("label", ""), params=dict(d.get("params") or {}), internal=[list(g) for g in d.get("internal") or []],
        electrical=dict(d.get("electrical") or {}), polarized=bool(d.get("polarized")), symmetric=bool(d.get("symmetric")),
        span=(int(span[0]), int(span[1])) if span else None, preferred_span=d.get("preferred_span"),
        offsets=d.get("offsets"), straddle=d.get("straddle"), visual=dict(d.get("visual") or {}), notes=d.get("notes", ""))


# ------------------------------------------------------------------ boards

@dataclass(frozen=True)
class Hole:
    """A breadboard hole: ``row`` is a-j, or a rail name (t+, t-, b+, b-); ``col`` is 1-based."""
    row: str
    col: int

    @property
    def is_rail(self) -> bool:
        return self.row in RAILS

    @property
    def half(self) -> str:
        if self.is_rail:
            return "rail"
        return "top" if self.row in TOP_ROWS else "bottom"

    @property
    def name(self) -> str:
        return f"{self.row}{self.col}"

    def __str__(self) -> str:
        return self.name


_HOLE = re.compile(r"^\s*([a-jA-J]|[tTbB][+\-])\s*(\d{1,3})\s*$")


def parse_hole(text: Any, where: str = "") -> Hole:
    m = _HOLE.match(str(text)) if isinstance(text, (str, int)) else None
    if not m:
        raise CircuitFormatError(f"{where}: {text!r} is not a breadboard hole (use e.g. \"a10\", or \"t+5\" for a rail)")
    return Hole(m.group(1).lower(), int(m.group(2)))


def looks_like_hole(text: Any) -> bool:
    return isinstance(text, str) and bool(_HOLE.match(text))


@dataclass
class BoardDef:
    id: str
    name: str
    columns: int
    rails: bool
    notes: str = ""

    def contains(self, h: Hole) -> bool:
        if h.is_rail and not self.rails:
            return False
        return 1 <= h.col <= self.columns

    @staticmethod
    def node(h: Hole) -> str:
        """The metal strip a hole belongs to: everything in one strip is joined."""
        if h.is_rail:
            return f"rail:{h.row}"
        return f"strip:{h.col}:{h.half}"

    @staticmethod
    def describe_node(node: str) -> str:
        kind, *rest = node.split(":")
        if kind == "rail":
            r = rest[0]
            return f"the {'top' if r[0] == 't' else 'bottom'} {'plus (+)' if r[1] == '+' else 'minus (-)'} rail"
        col, half = rest
        return f"column {col} rows {'a-e' if half == 'top' else 'f-j'}"

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name, "columns": self.columns, "rails": self.rails}


# ---------------------------------------------------------------- library

class Library:
    def __init__(self, parts: Dict[str, PartDef], boards: Dict[str, BoardDef]) -> None:
        self.parts = parts
        self.boards = boards

    def part(self, pid: str) -> Optional[PartDef]:
        return self.parts.get(pid)

    def board(self, bid: str) -> Optional[BoardDef]:
        return self.boards.get(bid)

    def prompt_text(self, ids: Optional[Sequence[str]] = None) -> str:
        return "\n".join(self.parts[i].summary_line() for i in (ids or sorted(self.parts)) if i in self.parts)


@lru_cache(maxsize=1)
def default_library() -> Library:
    parts_raw = json.loads((LIBRARY_DIR / "components.json").read_text(encoding="utf-8"))
    boards_raw = json.loads((LIBRARY_DIR / "boards.json").read_text(encoding="utf-8"))
    parts = {pid: _part(pid, d) for pid, d in parts_raw.items()}
    boards = {bid: BoardDef(id=bid, name=d["name"], columns=int(d["columns"]), rails=bool(d["rails"]),
                            notes=d.get("notes", "")) for bid, d in boards_raw.items()}
    return Library(parts, boards)


__all__ = ["CircuitFormatError", "PinDef", "PartDef", "BoardDef", "Hole", "Library", "default_library",
           "parse_value", "format_value", "parse_hole", "looks_like_hole", "ROWS", "RAILS"]
