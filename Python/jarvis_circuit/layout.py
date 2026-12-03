"""Deterministic breadboard layout and build steps for a circuit that only says what joins what.

    circuit = complete(Circuit.from_dict(data))   # fills circuit.layout and circuit.steps if missing

A model writes nets well and hole numbers badly, so (as with LEGO grid positions) the model gives
the nets and code does the placing:

  * the first supply net (5V) goes on the top plus rail, ground on the top minus rail (a second
    supply, e.g. 3V3, on the bottom rails);
  * every part on the board gets the leftmost position where each leg lands in a strip that is
    free or already belongs to that leg's net, preferring positions that share strips;
  * strips of one net are joined by jumpers, strips of a rail net get a jumper to their rail,
    and off-board pins (an Arduino header) get a jumper to their net.

The result always realises the intended nets exactly (``check_circuit`` verifies it).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .connectivity import NetView, intended
from .library import BOTTOM_ROWS, TOP_ROWS, BoardDef, CircuitFormatError, Hole
from .model import Circuit, Endpoint, Layout, PinRef, Placement, Step, Wire

Strip = Tuple[int, str]                 # (column, "top" | "bottom")
MAX_LEGS_PER_STRIP = 3                   # leave holes for jumpers
ROW_ORDER = {"top": "cdbea", "bottom": "hgijf"}
WIRE_CYCLE = ("yellow", "green", "blue", "orange", "white", "purple", "brown", "grey")
BLOCKED = -1                             # strip under a part's body: nothing goes there


class LayoutError(CircuitFormatError):
    """The circuit does not fit on the board."""


@dataclass
class _Board:
    board: BoardDef
    owner: Dict[Strip, int] = field(default_factory=dict)       # strip -> intended net id
    used: Set[Hole] = field(default_factory=set)
    legs: Dict[Strip, int] = field(default_factory=dict)
    order: List[Strip] = field(default_factory=list)           # strips in the order they were taken

    def rows(self, half: str) -> str:
        return TOP_ROWS if half == "top" else BOTTOM_ROWS

    def free_rows(self, strip: Strip, order: Optional[str] = None) -> List[str]:
        col, half = strip
        return [r for r in (order or ROW_ORDER[half]) if Hole(r, col) not in self.used]

    def take(self, strip: Strip, net: int) -> None:
        if strip not in self.owner:
            self.owner[strip] = net
            self.order.append(strip)

    def fresh_strip(self, net: int, prefer: str = "top") -> Strip:
        for col in range(1, self.board.columns + 1):
            for half in (prefer, "bottom" if prefer == "top" else "top"):
                if (col, half) not in self.owner and self._neighbours_ok((col, half)):
                    self.take((col, half), net)
                    return (col, half)
        raise LayoutError(f"the circuit does not fit on a {self.board.name}")

    def _neighbours_ok(self, strip: Strip) -> bool:
        return True

    def hole(self, strip: Strip, order: Optional[str] = None) -> Optional[Hole]:
        rows = self.free_rows(strip, order)
        if not rows:
            return None
        h = Hole(rows[0], strip[0])
        self.used.add(h)
        return h

    def rail_hole(self, rail: str, near: int) -> Hole:
        cols = sorted(range(1, self.board.columns + 1), key=lambda c: (abs(c - near), c))
        for c in cols:
            h = Hole(rail, c)
            if h not in self.used:
                self.used.add(h)
                return h
        raise LayoutError(f"the {rail} rail is full")


def _rails(circuit: Circuit, view: NetView, board: BoardDef) -> Dict[int, List[str]]:
    """net id -> rails it uses."""
    if not board.rails:
        return {}
    supplies: List[Tuple[float, int]] = []
    ground: Optional[int] = None
    for net in view.nets:
        if len({p.component for p in net.pins}) < 2:
            continue
        for ref in net.pins:
            pd = circuit.pin_def(ref)
            if pd.role == "power_out" and (net.id not in [s[1] for s in supplies]):
                v = pd.voltage if isinstance(pd.voltage, (int, float)) else 0
                supplies.append((float(v), net.id))
            if pd.role == "ground" and circuit.part(ref.component).is_source and ground is None:
                ground = net.id
    supplies.sort(key=lambda s: -s[0])
    out: Dict[int, List[str]] = {}
    if supplies:
        out[supplies[0][1]] = ["t+"]
    if ground is not None:
        out[ground] = ["t-"]
    if len(supplies) > 1:
        out[supplies[1][1]] = ["b+"]
        if ground is not None:
            out[ground].append("b-")
    return out


def _onboard_order(circuit: Circuit) -> List[str]:
    ids = [cid for cid, c in circuit.components.items() if c.part.onboard]
    return sorted(ids, key=lambda cid: (0 if circuit.part(cid).category == "mcu" else 1, ids.index(cid)))


def _place(circuit: Circuit, cid: str, view: NetView, b: _Board, rails: Dict[int, List[str]]) -> Placement:
    part = circuit.part(cid)
    net_of = lambda pin: view.net_of[PinRef(cid, pin)]
    spans = [None]
    if part.mount == "inline" and part.offsets is None and part.span:
        lo, hi = part.span
        pref = part.preferred_span or lo
        spans = sorted(range(lo, hi + 1), key=lambda s: (abs(s - pref), s))
    halves = ("top",) if part.mount == "straddle" else ("top", "bottom")
    best = None
    for span in spans:
        legs = part.leg_layout(span)
        width = max(o for _, o, _ in legs)
        for half in halves:
            for col0 in range(1, b.board.columns - width + 1):
                reuse, ok = 0, True
                strips: Dict[str, Strip] = {}
                for pin, off, side in legs:
                    h = half if side == "same" else side
                    s = (col0 + off, h)
                    owner = b.owner.get(s)
                    if owner is not None and owner != net_of(pin):
                        ok = False
                        break
                    if b.legs.get(s, 0) >= MAX_LEGS_PER_STRIP:
                        ok = False
                        break
                    if owner is not None:
                        reuse += 1
                    strips[pin] = s
                if not ok:
                    continue
                # legs on different nets must not share a strip
                seen: Dict[Strip, int] = {}
                for pin, s in strips.items():
                    if seen.setdefault(s, net_of(pin)) != net_of(pin):
                        ok = False
                if not ok:
                    continue
                # inline legs share a row; straddling legs use the rows beside the gap
                if part.mount == "straddle":
                    rows = {pin: ("e" if s[1] == "top" else "f") for pin, s in strips.items()}
                    if any(Hole(rows[p], s[0]) in b.used for p, s in strips.items()):
                        continue
                else:
                    common = [r for r in ROW_ORDER[half] if all(Hole(r, s[0]) not in b.used for s in strips.values())]
                    if not common:
                        continue
                    rows = {pin: common[0] for pin in strips}
                # an empty column between unrelated parts keeps the board readable
                fresh = [s for s in strips.values() if s not in b.owner]
                crowd = sum(1 for s in fresh for d in (-1, 1) if (s[0] + d, s[1]) in b.owner)
                score = (-reuse, crowd > 0, col0, half != "top", spans.index(span))
                if best is None or score < best[0]:
                    best = (score, strips, rows)
        if best is not None and best[0][0] < 0:
            break
    if best is None:
        raise LayoutError(f"no room for the {circuit.label(cid)} on a {b.board.name}")
    _, strips, rows = best
    holes: Dict[str, Hole] = {}
    for pin, s in strips.items():
        b.take(s, net_of(pin))
        h = Hole(rows[pin], s[0])
        b.used.add(h)
        b.legs[s] = b.legs.get(s, 0) + 1
        holes[pin] = h
    if part.mount == "straddle":
        # the body of a part across the gap covers the columns between its legs
        cols = [s[0] for s in strips.values()]
        for col in range(min(cols) + 1, max(cols)):
            for half in ("top", "bottom"):
                b.owner.setdefault((col, half), BLOCKED)
    return Placement(cid, holes)


def auto_layout(circuit: Circuit) -> Layout:
    board = circuit.board
    view = intended(circuit)
    layout = Layout(auto=True)
    wires: List[Wire] = []
    colors: Dict[int, str] = {}
    supply_nets = {view.net_of[r] for r in view.pins() if circuit.pin_def(r).role == "power_out"}
    ground_nets = {view.net_of[r] for r in view.pins()
                   if circuit.pin_def(r).role == "ground" and circuit.part(r.component).is_source}

    def color(net: int) -> str:
        if net not in colors:
            if net in ground_nets:
                colors[net] = "black"
            elif net in supply_nets:
                colors[net] = "red" if "red" not in colors.values() else "orange"
            else:
                used = [c for c in colors.values() if c in WIRE_CYCLE]
                colors[net] = WIRE_CYCLE[len(used) % len(WIRE_CYCLE)]
        return colors[net]

    def wire(a: Endpoint, b: Endpoint, net: int) -> None:
        wires.append(Wire(f"W{len(wires) + 1}", a, b, color(net)))

    offboard_pins: Dict[int, List[PinRef]] = {}
    for net in view.nets:
        if len({p.component for p in net.pins}) < 2:
            continue
        for ref in net.pins:
            if not circuit.part(ref.component).onboard and ref in set(circuit.used_pins()):
                offboard_pins.setdefault(net.id, []).append(ref)

    if board is None:
        for net in view.nets:
            pins = offboard_pins.get(net.id, [])
            if len(pins) > 2:
                raise LayoutError("a net joins more than two pins, which needs a breadboard")
            if len(pins) == 2:
                wire(Endpoint(pin=pins[0]), Endpoint(pin=pins[1]), net.id)
        layout.wires = wires
        return layout

    b = _Board(board)
    rails = _rails(circuit, view, board)
    for cid in _onboard_order(circuit):
        layout.placements[cid] = _place(circuit, cid, view, b, rails)

    # Strips already joined inside a part (a push button's facing legs) count as one: keep one per cluster.
    joined: Dict[Strip, Strip] = {}

    def root(s: Strip) -> Strip:
        while joined.get(s, s) != s:
            s = joined[s]
        return s

    for cid, pl in layout.placements.items():
        part = circuit.part(cid)
        for group in part.internal:
            strips_in = [(pl.pins[p].col, pl.pins[p].half) for p in group if p in pl.pins]
            for s in strips_in[1:]:
                ra, rb = root(strips_in[0]), root(s)
                if ra != rb:
                    joined[rb] = ra
    net_strips: Dict[int, List[Strip]] = {}
    for s in b.order:
        if root(s) == s or root(s) not in b.owner:
            net_strips.setdefault(b.owner[s], []).append(s)

    for net in view.nets:
        nid = net.id
        strips = net_strips.get(nid, [])
        pins = offboard_pins.get(nid, [])
        rail_list = rails.get(nid, [])
        if len({p.component for p in net.pins}) < 2 and not pins:
            continue
        if rail_list:
            for s in strips:
                rail = next((r for r in rail_list if (r[0] == "t") == (s[1] == "top")), rail_list[0])
                h = b.hole(s, "abcde" if s[1] == "top" else "jihgf")
                if h is None:
                    raise LayoutError(f"no free hole in column {s[0]} for a jumper")
                wire(Endpoint(hole=h), Endpoint(hole=b.rail_hole(rail, s[0])), nid)
            for ref in pins:
                wire(Endpoint(pin=ref), Endpoint(hole=b.rail_hole(rail_list[0], 1)), nid)
            if len(rail_list) > 1:
                wire(Endpoint(hole=b.rail_hole(rail_list[0], board.columns)),
                     Endpoint(hole=b.rail_hole(rail_list[1], board.columns)), nid)
            continue
        if not strips:
            if len(pins) == 2:
                wire(Endpoint(pin=pins[0]), Endpoint(pin=pins[1]), nid)
                continue
            if not pins:
                continue
            strips = [b.fresh_strip(nid)]
        need = 2 * (len(strips) - 1) + len(pins)
        capacity = sum(len(b.free_rows(s)) for s in strips)
        while capacity < need:
            strips.append(b.fresh_strip(nid, strips[-1][1]))
            need += 2
            capacity += 5
        for s1, s2 in zip(strips, strips[1:]):
            h1, h2 = b.hole(s1, "abcde" if s1[1] == "top" else "jihgf"), b.hole(s2, "abcde" if s2[1] == "top" else "jihgf")
            if h1 is None or h2 is None:
                raise LayoutError("ran out of holes while joining strips")
            wire(Endpoint(hole=h1), Endpoint(hole=h2), nid)
        k = 0
        for ref in pins:
            for _ in range(len(strips)):
                s = strips[k % len(strips)]
                k += 1
                h = b.hole(s, "abcde" if s[1] == "top" else "jihgf")
                if h is not None:
                    wire(Endpoint(pin=ref), Endpoint(hole=h), nid)
                    break
            else:
                raise LayoutError("ran out of holes for a jumper from an off-board part")
    layout.wires = wires
    return layout


# ------------------------------------------------------------------ steps

def _where(circuit: Circuit, e: Endpoint) -> str:
    if e.hole is not None:
        if e.hole.is_rail:
            return f"the {BoardDef.describe_node(BoardDef.node(e.hole))[4:]} ({e.hole})"
        return str(e.hole)
    return circuit.describe_pin(e.pin)


def wire_text(circuit: Circuit, w: Wire) -> str:
    return f"a {w.color + ' ' if w.color else ''}jumper from {_where(circuit, w.a)} to {_where(circuit, w.b)}"


def placement_text(circuit: Circuit, pl: Placement) -> str:
    part = circuit.part(pl.component)
    legs = []
    for pin, hole in pl.pins.items():
        legs.append(f"{circuit.describe_pin(PinRef(pl.component, pin)).split(') ', 1)[-1]} in {hole}")
    if part.mount == "straddle":
        if part.category == "mcu":
            first = part.straddle["top"][0]
            last = part.straddle["top"][-1]
            return (f"Press the {circuit.label(pl.component)} across the centre gap: pin {first} in {pl.pins[first]} "
                    f"through pin {last} in {pl.pins[last]}, the other row of pins in row f.")
        holes = ", ".join(str(h) for h in pl.pins.values())
        return f"Press the {circuit.label(pl.component)} across the centre gap, legs in {holes}."
    return f"Push the {circuit.label(pl.component)} into the breadboard: " + ", ".join(legs) + "."


def _mistakes(circuit: Circuit, cid: str) -> List[str]:
    part = circuit.part(cid)
    out = []
    if part.id in ("led", "rgb_led"):
        out.append("LED turned around: the long leg (anode) must go where the current comes from.")
    if part.id == "resistor":
        out.append("Both resistor legs in the same column, which bypasses it.")
    if part.id == "pushbutton":
        out.append("Button turned 90 degrees so it is always pressed; its legs must straddle the centre gap.")
    if part.polarized and part.id not in ("led", "rgb_led"):
        out.append(f"{part.name} the wrong way round.")
    if part.mount == "inline" and part.id != "resistor":
        out.append("A leg one column off, so it is not in the same column as the part it should join.")
    return out


def auto_steps(circuit: Circuit) -> List[Step]:
    layout = circuit.layout or Layout()
    steps: List[Step] = []
    placed_strips: Set[str] = set()
    assigned: Set[str] = set()

    def strip_ready(e: Endpoint) -> bool:
        return e.hole is None or e.hole.is_rail or BoardDef.node(e.hole) in placed_strips

    board_wires = [w for w in layout.wires if w.a.hole is not None and w.b.hole is not None]
    leg_strips = {BoardDef.node(h) for p in layout.placements.values() for h in p.pins.values()}

    for cid in [c for c in _onboard_order(circuit) if c in layout.placements]:
        pl = layout.placements[cid]
        for h in pl.pins.values():
            placed_strips.add(BoardDef.node(h))
        # strips with no legs (extensions) are ready once their jumpers' other ends are
        changed = True
        new_wires: List[Wire] = []
        while changed:
            changed = False
            for w in board_wires:
                if w.id in assigned:
                    continue
                ready_a, ready_b = strip_ready(w.a), strip_ready(w.b)
                if ready_a and ready_b:
                    new_wires.append(w)
                    assigned.add(w.id)
                    changed = True
                elif ready_a or ready_b:
                    other = w.b if ready_a else w.a
                    if BoardDef.node(other.hole) not in leg_strips:
                        placed_strips.add(BoardDef.node(other.hole))
                        new_wires.append(w)
                        assigned.add(w.id)
                        changed = True
        text = placement_text(circuit, pl)
        if new_wires:
            text += " Then add " + "; ".join(wire_text(circuit, w) for w in new_wires) + "."
        steps.append(Step(len(steps) + 1, f"Place the {circuit.components[cid].label}", text, "build", [cid],
                          [w.id for w in new_wires], _expect(circuit, [cid], new_wires), _mistakes(circuit, cid)))

    leftovers = [w for w in board_wires if w.id not in assigned]
    if leftovers:
        steps.append(Step(len(steps) + 1, "Join the rails" if all(w.a.hole.is_rail for w in leftovers) else "Add jumpers",
                          "Add " + "; ".join(wire_text(circuit, w) for w in leftovers) + ".", "build", [],
                          [w.id for w in leftovers], _expect(circuit, [], leftovers), []))
        assigned.update(w.id for w in leftovers)

    off = [w for w in layout.wires if w.id not in assigned]
    mcus = [cid for cid, c in circuit.components.items() if c.part.category == "mcu" and not c.part.onboard]
    others = [cid for cid, c in circuit.components.items() if not c.part.onboard and cid not in mcus]
    sources = [cid for cid in others if circuit.part(cid).category == "power"]
    others = [cid for cid in others if cid not in sources]

    def touches(w: Wire, cid: str) -> bool:
        return any(e.pin is not None and e.pin.component == cid for e in (w.a, w.b))

    for cid in mcus:
        mine = [w for w in off if touches(w, cid) and not any(touches(w, o) for o in others + sources)]
        power = [w for w in mine if circuit.pin_def(next(e.pin for e in (w.a, w.b) if e.pin and e.pin.component == cid)).role
                 in ("power_out", "ground")]
        signal = [w for w in mine if w not in power]
        if power:
            steps.append(Step(len(steps) + 1, f"Power wires from the {circuit.components[cid].label}",
                              "With the USB cable unplugged, add " + "; ".join(wire_text(circuit, w) for w in power) + ".",
                              "build", [], [w.id for w in power], _expect(circuit, [], power),
                              ["5V and GND swapped.", "A wire in the 3V3 pin instead of 5V."]))
        for i in range(0, len(signal), 3):
            chunk = signal[i:i + 3]
            steps.append(Step(len(steps) + 1, f"Signal wires from the {circuit.components[cid].label}",
                              "Add " + "; ".join(wire_text(circuit, w) for w in chunk) + ".", "build", [],
                              [w.id for w in chunk], _expect(circuit, [], chunk),
                              ["A wire in the neighbouring Arduino pin.", "A wire one column off on the breadboard."]))
        off = [w for w in off if w not in mine]
    for cid in others + sources:
        mine = [w for w in off if touches(w, cid)]
        kind = "power" if cid in sources else "build"
        verb = "Connect the" if cid in sources else "Connect the"
        lead = "Last, connect power: " if cid in sources else ""
        text = f"{lead}{verb} {circuit.label(cid)}: " + "; ".join(wire_text(circuit, w) for w in mine) + "." if mine else \
            f"{verb} {circuit.label(cid)}."
        steps.append(Step(len(steps) + 1, f"Connect the {circuit.components[cid].label}", text, kind, [cid],
                          [w.id for w in mine], _expect(circuit, [cid], mine), _mistakes(circuit, cid)))
        off = [w for w in off if w not in mine]
    if off:
        steps.append(Step(len(steps) + 1, "Remaining wires", "Add " + "; ".join(wire_text(circuit, w) for w in off) + ".",
                          "build", [], [w.id for w in off], _expect(circuit, [], off), []))

    if circuit.firmware is not None:
        steps.append(Step(len(steps) + 1, "Upload the sketch",
                          f"Check the wiring once more, then plug the {circuit.components[circuit.firmware.target].label} "
                          "into the computer with the USB cable and upload the sketch from the Arduino IDE.",
                          "upload", [], [], f"The {circuit.components[circuit.firmware.target].label}'s power light is on "
                          "and the IDE says the upload is done.",
                          ["Wrong board or port selected in the IDE.", "Plugging in before the wiring is finished."]))
    elif mcus and not sources:
        steps.append(Step(len(steps) + 1, "Power on", f"Check the wiring, then plug the "
                          f"{circuit.components[mcus[0]].label} into USB power.", "power", [], [],
                          "The Arduino's power light is on.", []))
    if circuit.behaviour:
        steps.append(Step(len(steps) + 1, "Test it", f"Watch the circuit: {circuit.behaviour}", "test", [], [],
                          circuit.behaviour, ["If nothing happens, unplug power and check each step's wiring again."]))
    return steps


def _expect(circuit: Circuit, comps: List[str], wires: List[Wire]) -> str:
    bits = []
    layout = circuit.layout
    for cid in comps:
        pl = layout.placements.get(cid) if layout else None
        if pl:
            bits.append(f"the {circuit.components[cid].label} sits in {', '.join(str(h) for h in pl.pins.values())}")
        else:
            bits.append(f"the {circuit.components[cid].label} is next to the board")
    for w in wires:
        bits.append(f"{wire_text(circuit, w)} is in place")
    text = "; ".join(bits)
    return (text[0].upper() + text[1:] + ".") if text else "The step is done."


def complete(circuit: Circuit) -> Circuit:
    """Fill in a layout and steps when the circuit does not have them. Returns the same circuit."""
    if circuit.board is None and any(len({p.component for p in n.pins}) > 2 or len(n.pins) > 2 for n in circuit.nets):
        circuit.board = circuit.library.board("breadboard_half")
        circuit.assumptions.append("A half-size breadboard joins the wires that meet at one point.")
    if circuit.layout is None:
        errors = []
        candidates = [circuit.board] if circuit.board is not None else [None]
        if circuit.board is not None and circuit.board.id != "breadboard_full":
            candidates.append(circuit.library.board("breadboard_full"))
        for board in candidates:
            circuit.board = board
            try:
                circuit.layout = auto_layout(circuit)
                break
            except LayoutError as exc:
                errors.append(str(exc))
        if circuit.layout is None:
            raise LayoutError("; ".join(errors))
    if not circuit.steps:
        circuit.steps = auto_steps(circuit)
    return circuit


__all__ = ["LayoutError", "auto_layout", "auto_steps", "complete", "wire_text", "placement_text"]
