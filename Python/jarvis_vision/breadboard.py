"""A second domain, to prove the core is not LEGO-only: parts on a solderless breadboard.

Board model (the usual one): 30 columns numbered 1..30, 10 rows 0..9 (a..j). Within one
column, rows 0-4 are joined together and rows 5-9 are joined together; the two halves are
separate (the centre gap). A hole is (col, row). An Entity's location is its first leg's hole.

  resistor  legs at (col, row) and (col + span, row); span defaults to 3
  led       legs at (col, row) and (col + 1, row); the anode is the first leg unless
            attributes.anode == "right"
  wire      from (col, row) to (attributes.to_col, attributes.to_row)
  battery   plus lead at (col, row), minus lead at (attributes.to_col, attributes.to_row)

What check_board looks at is electrical and deterministic, not a simulation:
parts you have, holes in range, two legs in one hole, no power source, a short circuit
(plus joined to minus by wires alone), an LED with no resistor in its path, and a circuit
that is not closed or has the LED backwards. Anything else (values, ratings) is unchecked.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .designcheck import DesignReport, Issue
from .inventory import compare
from .models import BuildSpec, Entity
from .perception import InventoryItem

COLS, ROWS = 30, 10
Hole = Tuple[int, int]
Net = Tuple[int, int]            # (column, half)


def net_of(h: Hole) -> Net:
    return (h[0], 0 if h[1] < 5 else 1)


def _int(v, default=None):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def pins(e: Entity) -> Optional[List[Hole]]:
    """The holes an entity's legs go into, first leg first, or None if we don't model it."""
    if len(e.location) != 2:
        return None
    c, r = int(e.location[0]), int(e.location[1])
    a = e.attributes
    if e.kind == "resistor":
        return [(c, r), (c + (_int(a.get("span"), 3)), r)]
    if e.kind == "led":
        first, second = (c, r), (c + 1, r)
        return [second, first] if a.get("anode") == "right" else [first, second]
    if e.kind in ("wire", "battery"):
        tc, tr = _int(a.get("to_col")), _int(a.get("to_row"))
        return None if tc is None or tr is None else [(c, r), (tc, tr)]
    return None


IDENTITY = ("color", "value")     # what tells two parts apart on the shelf; the rest is how they are placed


def need_of(build: BuildSpec, through_step: Optional[int] = None) -> List[InventoryItem]:
    """Parts a build needs, counted by kind + color/value only (not leg positions or polarity)."""
    from collections import Counter
    count: Counter = Counter()
    for s in build.steps:
        if through_step is not None and s.index > through_step:
            continue
        for e in s.adds:
            count[(e.kind, tuple(sorted((k, str(v)) for k, v in e.attributes.items() if k in IDENTITY)))] += 1
    return [InventoryItem(k, dict(a), n, 1.0) for (k, a), n in sorted(count.items())]


def _name(e: Entity) -> str:
    extra = e.attributes.get("color") or e.attributes.get("value") or ""
    return f"{extra + ' ' if extra else ''}{e.kind} at {tuple(e.location)}"


class _Find:
    def __init__(self):
        self.p: Dict[Net, Net] = {}

    def find(self, x: Net) -> Net:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: Net, b: Net) -> None:
        self.p[self.find(a)] = self.find(b)


def check_board(build: BuildSpec, inventory: Optional[Sequence[InventoryItem]] = None) -> DesignReport:
    rep = DesignReport()
    parts: List[Tuple[int, Entity, List[Hole]]] = []
    for s in build.steps:
        for e in s.adds:
            rep.parts += 1
            p = pins(e)
            if p is None:
                rep.unchecked += 1
            else:
                parts.append((s.index, e, p))

    if inventory is not None:
        for line in compare(need_of(build), inventory).missing:
            label = " ".join(str(v) for v in (*line.attributes.values(), line.kind))
            rep.issues.append(Issue("error", "not_enough_parts",
                                    f"needs {line.need} x {label} but only {line.have} available"))

    used: Dict[Hole, Entity] = {}
    for step, e, p in parts:
        for h in p:
            if not (1 <= h[0] <= COLS and 0 <= h[1] < ROWS):
                rep.issues.append(Issue("error", "off_board", f"{_name(e)} has a leg at {h}, off the board", step))
            elif h in used and e.kind != "wire" and used[h].kind != "wire":
                rep.issues.append(Issue("error", "hole_taken",
                                        f"{_name(e)} and {_name(used[h])} are in the same hole {h}", step))
            else:
                used.setdefault(h, e)

    leds = [x for x in parts if x[1].kind == "led"]
    batteries = [x for x in parts if x[1].kind == "battery"]
    if leds and not batteries:
        rep.issues.append(Issue("error", "no_power", "the circuit has an LED but no battery"))
    if not leds or not batteries:
        return rep

    uf = _Find()
    for _, e, p in parts:
        if e.kind == "wire":
            uf.union(net_of(p[0]), net_of(p[1]))
    plus, minus = uf.find(net_of(batteries[0][2][0])), uf.find(net_of(batteries[0][2][1]))
    if plus == minus:
        rep.issues.append(Issue("error", "short_circuit",
                                "the battery's plus and minus are joined by wire alone (short circuit)"))
        return rep

    def reachable(use_resistors: bool) -> bool:
        edges: Dict[Net, List[Net]] = {}
        for _, e, p in parts:
            a, b = uf.find(net_of(p[0])), uf.find(net_of(p[1]))
            if e.kind == "led":
                edges.setdefault(a, []).append(b)             # current flows anode -> cathode only
            elif e.kind == "resistor" and use_resistors:
                edges.setdefault(a, []).append(b)
                edges.setdefault(b, []).append(a)
        seen, stack = {plus}, [plus]
        while stack:
            for nxt in edges.get(stack.pop(), []):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return minus in seen

    if reachable(use_resistors=False):
        rep.issues.append(Issue("error", "led_no_resistor",
                                "current can reach the LED without passing a resistor, so it would burn out"))
    elif not reachable(use_resistors=True):
        rep.issues.append(Issue("error", "open_circuit",
                                "no complete path from battery plus through the LED and a resistor to minus "
                                "(a gap, or the LED is the wrong way round)"))
    return rep
