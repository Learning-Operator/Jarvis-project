"""Which pins are actually joined: from the intended nets, or from where legs and wires really are.

    view = intended(circuit)                 # nets as designed (plus pins joined inside a part)
    built = physical(circuit, step=3)        # nets the layout makes after step 3
    diff = differences(view, built, pins)    # missing and unintended connections

A physical net is everything joined through breadboard strips, rails, wires, and pins joined
inside a part (an Arduino's GND pins, a push button's leg pairs). Holes themselves never matter
to the comparison: two layouts are the same circuit when they join the same pins.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .library import BoardDef, Hole
from .model import Circuit, PinRef, Wire


class _UF:
    def __init__(self) -> None:
        self.p: Dict[object, object] = {}

    def add(self, x: object) -> None:
        self.p.setdefault(x, x)

    def find(self, x: object) -> object:
        self.add(x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: object, b: object) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb

    def groups(self) -> List[List[object]]:
        out: Dict[object, List[object]] = {}
        for x in list(self.p):
            out.setdefault(self.find(x), []).append(x)
        return list(out.values())


@dataclass
class ElecNet:
    id: int
    pins: List[PinRef]
    nodes: List[str] = field(default_factory=list)     # breadboard strips and rails in this net
    names: List[str] = field(default_factory=list)     # intended net names it covers

    @property
    def name(self) -> str:
        return "+".join(self.names) if self.names else f"N{self.id}"


@dataclass
class NetView:
    nets: List[ElecNet]
    net_of: Dict[PinRef, int]

    def net(self, ref: PinRef) -> Optional[ElecNet]:
        i = self.net_of.get(ref)
        return self.nets[i] if i is not None else None

    def same(self, a: PinRef, b: PinRef) -> bool:
        return a in self.net_of and b in self.net_of and self.net_of[a] == self.net_of[b]

    def pins(self) -> Set[PinRef]:
        return set(self.net_of)


def present(circuit: Circuit, step: Optional[int] = None) -> Tuple[Set[str], List[Wire]]:
    """Components and wires in place after ``step`` (None: the finished circuit).

    Off-board parts that no step places (the Arduino, a battery) are there from the start;
    wires no step lists arrive at the end."""
    wires = circuit.layout.wires if circuit.layout else []
    if not circuit.steps or step is None or step >= len(circuit.steps):
        return set(circuit.components), list(wires)
    placed_somewhere = {c for s in circuit.steps for c in s.place}
    comps = {cid for cid in circuit.components if cid not in placed_somewhere and not circuit.part(cid).onboard}
    wids: Set[str] = set()
    for s in circuit.steps:
        if s.index <= step:
            comps.update(s.place)
            wids.update(s.wires)
    return comps, [w for w in wires if w.id in wids]


def _build(circuit: Circuit, comps: Iterable[str], uf: _UF) -> List[PinRef]:
    pins: List[PinRef] = []
    for cid in comps:
        part = circuit.part(cid)
        for p in part.pins:
            ref = PinRef(cid, p.name)
            uf.add(ref)
            pins.append(ref)
        for group in part.internal:
            first = PinRef(cid, part.pin(group[0]).name)
            for other in group[1:]:
                uf.union(first, PinRef(cid, part.pin(other).name))
    return pins


def _view(circuit: Circuit, uf: _UF, pins: List[PinRef]) -> NetView:
    names_of = {ref: n.name for n in circuit.nets for ref in n.pins}
    pinset = set(pins)
    nets: List[ElecNet] = []
    net_of: Dict[PinRef, int] = {}
    for group in sorted(uf.groups(), key=lambda g: sorted(str(x) for x in g)):
        gp = sorted(x for x in group if isinstance(x, PinRef) and x in pinset)
        if not gp:
            continue
        nodes = sorted(str(x) for x in group if isinstance(x, str))
        names = sorted({names_of[p] for p in gp if p in names_of})
        net = ElecNet(len(nets), gp, nodes, names)
        nets.append(net)
        for p in gp:
            net_of[p] = net.id
    return NetView(nets, net_of)


def intended(circuit: Circuit, comps: Optional[Iterable[str]] = None) -> NetView:
    comps = set(circuit.components if comps is None else comps)
    uf = _UF()
    pins = _build(circuit, comps, uf)
    for n in circuit.nets:
        inside = [p for p in n.pins if p.component in comps]
        for p in inside[1:]:
            uf.union(inside[0], p)
    return _view(circuit, uf, pins)


def endpoint_node(e) -> object:
    return BoardDef.node(e.hole) if e.hole is not None else e.pin


def physical(circuit: Circuit, step: Optional[int] = None) -> NetView:
    """The nets the layout makes after ``step``. Without a layout, the circuit is wired as designed."""
    if circuit.layout is None:
        comps, _ = present(circuit, step)
        return intended(circuit, comps)
    comps, wires = present(circuit, step)
    uf = _UF()
    pins = _build(circuit, comps, uf)
    for cid in comps:
        pl = circuit.layout.placements.get(cid)
        if pl is None:
            continue
        for pin, hole in pl.pins.items():
            uf.union(PinRef(cid, pin), BoardDef.node(hole))
    for w in wires:
        a, b = endpoint_node(w.a), endpoint_node(w.b)
        if isinstance(a, PinRef) and a.component not in comps:
            continue
        if isinstance(b, PinRef) and b.component not in comps:
            continue
        uf.union(a, b)
    return _view(circuit, uf, pins)


@dataclass
class Differences:
    missing: List[Tuple[str, List[PinRef]]] = field(default_factory=list)       # intended net, pins not joined to the rest
    unintended: List[Tuple[List[str], List[PinRef]]] = field(default_factory=list)  # nets wrongly joined, pins involved

    @property
    def same(self) -> bool:
        return not self.missing and not self.unintended


def differences(expected: NetView, actual: NetView, pins: Optional[Set[PinRef]] = None,
                check_missing: bool = True) -> Differences:
    """Compare two nettings on ``pins``. Missing: pins that should be joined but are not.
    Unintended: one actual net that covers pins of two or more intended nets."""
    pins = pins if pins is not None else expected.pins() & actual.pins()
    out = Differences()
    # pins that are "connected to something" in the design; lone pins (unused Arduino pins) don't matter
    def label(ref: PinRef) -> str:
        net = expected.net(ref)
        if net is None:
            return str(ref)
        return net.name if (net.names or len(net.pins) > 1) else str(ref)

    seen = set()
    for ref in sorted(pins):
        a = actual.net(ref)
        if a is None or a.id in seen:
            continue
        seen.add(a.id)
        inside = [p for p in a.pins if p in pins]
        groups: Dict[int, List[PinRef]] = {}
        for p in inside:
            e = expected.net(p)
            if e is None:
                continue
            groups.setdefault(e.id, []).append(p)
        meaningful = {k: v for k, v in groups.items()
                      if len(expected.nets[k].pins) > 1 or expected.nets[k].names}
        if len(meaningful) > 1:
            names = sorted({label(v[0]) for v in meaningful.values()})
            out.unintended.append((names, sorted(p for v in meaningful.values() for p in v)))
    if check_missing:
        done = set()
        for ref in sorted(pins):
            e = expected.net(ref)
            if e is None or e.id in done or len(e.pins) < 2:
                continue
            done.add(e.id)
            inside = [p for p in e.pins if p in pins]
            parts: Dict[int, List[PinRef]] = {}
            for p in inside:
                a = actual.net(p)
                parts.setdefault(a.id if a is not None else -1, []).append(p)
            if len(parts) > 1:
                biggest = max(parts.values(), key=len)
                stray = sorted(p for v in parts.values() if v is not biggest for p in v)
                out.missing.append((e.name, stray))
    return out


__all__ = ["ElecNet", "NetView", "Differences", "present", "intended", "physical", "differences", "endpoint_node"]
