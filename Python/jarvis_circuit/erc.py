"""Electrical rule checks: the mistakes that burn parts or stop a beginner's circuit from working.

Runs on a NetView (the designed nets, or the nets a layout really makes). Deterministic graph
checks with simple DC arithmetic, not a simulation:

  short_circuit         a supply joined to ground by wire alone (or through a pressed button,
                        a switched-on transistor, a diode)
  supply_conflict       two different supply voltages joined
  driver_conflict       an output pin joined to a supply, ground, or another output
  no_current_limit      an LED with no resistor between it and the source
  led_overcurrent       (V - Vf) / R above the LED's rating; pin_overcurrent above an Arduino pin's
  led_reversed          the only path through an LED is backwards; led_no_path: no path at all
  no_base_resistor      a transistor base driven with no resistor
  gpio_drives_motor     a motor straight on an Arduino pin; no_flyback_diode across a switched motor
  unpowered, no_ground, voltage_too_high / voltage_too_low, power_budget   for modules
  i2c_wrong_pin, i2c_address_conflict, floating_input, no_common_ground, capacitor_reversed,
  component_shorted, switch_always_closed, dangling_pin

``modes`` says what each Arduino pin does (from the sketch, see firmware.read_sketch). Without a
sketch, a pin wired to a button or sensor output is taken as an input and any other as an output.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .connectivity import NetView
from .model import Circuit, PinRef
from .report import Issue

MAX_PATHS = 4000
MAX_DEPTH = 10


@dataclass
class Edge:
    kind: str                 # resistor | junction | channel | load | switch
    comp: str
    a: int                    # net ids
    b: int
    pins: Tuple[str, str]
    ohms: float = 0.0
    variable: bool = False
    directed: bool = False    # current only flows a -> b
    vf: float = 0.0
    info: Dict = field(default_factory=dict)


@dataclass
class Source:
    net: int
    volts: float
    pin: PinRef
    gpio: bool
    limit_ma: Optional[float] = None
    abs_ma: Optional[float] = None


def _volts(circuit: Circuit, ref: PinRef) -> Optional[float]:
    pd = circuit.pin_def(ref)
    v = pd.voltage
    if isinstance(v, str) and v.startswith("param:"):
        return circuit.components[ref.component].value(v.split(":", 1)[1])
    return float(v) if v is not None else None


def infer_modes(circuit: Circuit, view: NetView) -> Dict[PinRef, str]:
    """Guess what each wired Arduino pin does when there is no sketch."""
    modes: Dict[PinRef, str] = {}
    for cid, c in circuit.components.items():
        if c.part.category != "mcu":
            continue
        for p in c.part.pins:
            if p.role != "gpio":
                continue
            ref = PinRef(cid, p.name)
            net = view.net(ref)
            if net is None or len(net.pins) < 2:
                continue
            roles = {circuit.pin_def(q).role for q in net.pins if q.component != cid}
            if roles & {"switch", "signal_out"} or any(circuit.part(q.component).category == "sensor" for q in net.pins
                                                       if q.component != cid):
                modes[ref] = "input"
            elif roles & {"i2c_sda", "i2c_scl", "signal"}:
                modes[ref] = "bus"
            else:
                modes[ref] = "output"
    return modes


def check_electrical(circuit: Circuit, view: NetView, modes: Optional[Dict[PinRef, str]] = None,
                     step: Optional[int] = None) -> List[Issue]:
    issues: List[Issue] = []
    keys = set()

    def add(sev: str, code: str, msg: str, subject: List[str]) -> None:
        k = (code, tuple(sorted(subject)))
        if k not in keys:
            keys.add(k)
            issues.append(Issue(sev, code, msg, step, subject))

    comps = {r.component for r in view.pins()}
    modes = modes if modes is not None else infer_modes(circuit, view)
    pin_label = circuit.describe_pin

    # ---------------------------------------------------------- per-net roles
    supplies: Dict[int, List[Tuple[PinRef, float]]] = {}
    grounds: Set[int] = set()
    ground_of_source: Dict[str, Set[int]] = {}
    for ref in view.pins():
        pd = circuit.pin_def(ref)
        part = circuit.part(ref.component)
        net = view.net_of[ref]
        if pd.role == "power_out":
            v = _volts(circuit, ref)
            if v is not None:
                supplies.setdefault(net, []).append((ref, v))
        if pd.role == "ground" and part.is_source:
            grounds.add(net)
            ground_of_source.setdefault(ref.component, set()).add(net)

    sources: List[Source] = []
    for net, items in supplies.items():
        ref, v = items[0]
        sources.append(Source(net, v, ref, gpio=False, limit_ma=circuit.pin_def(ref).max_ma))
    for ref, mode in modes.items():
        if mode == "output" and ref in view.net_of:
            el = circuit.part(ref.component).electrical
            sources.append(Source(view.net_of[ref], float(el.get("logic_v", 5.0)), ref, gpio=True,
                                  limit_ma=el.get("pin_max_ma"), abs_ma=el.get("pin_abs_ma")))

    for net, items in supplies.items():
        volts = sorted({v for _, v in items})
        if net in grounds:
            add("error", "short_circuit", f"{pin_label(items[0][0])} is joined straight to ground: a short circuit",
                [str(items[0][0])])
        if len(volts) > 1:
            add("error", "supply_conflict", "different supply voltages are joined together: " +
                ", ".join(f"{pin_label(r)} ({v:g} V)" for r, v in items), [str(r) for r, _ in items])
    out_by_net: Dict[int, List[PinRef]] = {}
    for s in sources:
        if s.gpio:
            out_by_net.setdefault(s.net, []).append(s.pin)
    for net, outs in out_by_net.items():
        if net in supplies or net in grounds:
            what = "ground" if net in grounds else f"{supplies[net][0][1]:g} V"
            add("error", "driver_conflict", f"output pin {outs[0].pin} is joined straight to {what}; "
                                            "it would be damaged when it drives the other way", [str(outs[0])])
        if len(outs) > 1:
            add("error", "driver_conflict", "two output pins are joined: " + ", ".join(o.pin for o in outs),
                [str(o) for o in outs])
        drivers = [q for q in view.nets[net].pins if circuit.pin_def(q).role == "signal_out"]
        if drivers:
            add("error", "driver_conflict", f"output pin {outs[0].pin} is joined to the output {pin_label(drivers[0])}; "
                                            "set the pin as an input", [str(outs[0]), str(drivers[0])])

    # ---------------------------------------------------------------- edges
    edges: List[Edge] = []
    for cid in sorted(comps):
        c = circuit.components[cid]
        el = c.part.electrical
        n = lambda pin: view.net_of.get(PinRef(cid, c.part.pin(pin).name))
        for r in el.get("resistors", []):
            ohms = c.value(r["param"]) if r.get("param") else r.get("ohms", 0.0)
            edges.append(Edge("resistor", cid, n(r["a"]), n(r["b"]), (r["a"], r["b"]), float(ohms or 0.0),
                              variable=bool(r.get("variable"))))
        for j in el.get("junctions", []):
            vf = j.get("vf", 0.7)
            color = j.get("color") or c.params.get("color")
            if j.get("kind") == "led" and color and el.get("vf_by_color"):
                vf = el["vf_by_color"].get(str(color).lower(), vf)
            edges.append(Edge("junction", cid, n(j["from"]), n(j["to"]), (j["from"], j["to"]), directed=True, vf=vf,
                              info={**j, "color": color}))
        for ch in el.get("channels", []):
            edges.append(Edge("channel", cid, n(ch["from"]), n(ch["to"]), (ch["from"], ch["to"]), directed=True, info=ch))
        for ld in el.get("loads", []):
            edges.append(Edge("load", cid, n(ld["a"]), n(ld["b"]), (ld["a"], ld["b"]), directed=bool(ld.get("directed")),
                              info=ld))
        for sw in el.get("switches", []):
            edges.append(Edge("switch", cid, n(sw[0]), n(sw[1]), (sw[0], sw[1])))

    live: List[Edge] = []
    for e in edges:
        if e.a is None or e.b is None:
            continue
        if e.a == e.b:
            if e.variable:
                continue
            label = circuit.label(e.comp)
            if e.kind == "switch":
                add("warning", "switch_always_closed", f"both sides of the {label} are joined, so pressing it changes "
                    "nothing; turn it a quarter turn so it straddles the centre gap", [e.comp])
            elif e.kind in ("resistor", "junction", "load"):
                add("warning", "component_shorted", f"both legs of the {label} ({e.pins[0]} and {e.pins[1]}) are in the "
                    "same net, so it is bypassed; move one leg to another column", [e.comp])
            continue
        live.append(e)

    adj: Dict[int, List[Tuple[Edge, bool]]] = {}
    for e in live:
        adj.setdefault(e.a, []).append((e, True))
        adj.setdefault(e.b, []).append((e, False))

    lit: Set[Tuple[str, Tuple[str, str]]] = set()
    reversed_junctions: Set[Tuple[str, Tuple[str, str]]] = set()
    switched_loads: Set[str] = set()

    gpio_sinks = {s.net for s in sources if s.gpio}      # an output pin set LOW sinks current too

    def walk(src: Source):
        sinks = grounds if src.gpio else grounds | gpio_sinks
        count = 0
        stack: List[Tuple[int, List[Tuple[Edge, bool]], Set[int]]] = [(src.net, [], {src.net})]
        while stack and count < MAX_PATHS:
            node, path, seen = stack.pop()
            if node in sinks and path:
                count += 1
                yield path
                continue
            if len(path) >= MAX_DEPTH:
                continue
            for e, fwd in adj.get(node, []):
                nxt = e.b if fwd else e.a
                if nxt in seen or (nxt in supplies and nxt not in grounds):
                    continue
                stack.append((nxt, path + [(e, fwd)], seen | {nxt}))

    for src in sources:
        if src.net in grounds:
            continue
        who = f"pin {src.pin.pin}" if src.gpio else pin_label(src.pin)
        for path in walk(src):
            backwards = [(e, f) for e, f in path if e.directed and not f]
            if backwards:
                if len(backwards) == 1 and backwards[0][0].kind == "junction":
                    e = backwards[0][0]
                    reversed_junctions.add((e.comp, e.pins))
                continue
            ohms = sum(e.ohms for e, _ in path if e.kind == "resistor" and not e.variable)
            variable = any(e.variable for e, _ in path)
            loads = [e for e, _ in path if e.kind == "load"]
            junctions = [e for e, _ in path if e.kind == "junction"]
            vf = sum(e.vf for e in junctions)
            via = ""
            if any(e.kind == "switch" for e, _ in path):
                via = " when the button is pressed"
            elif any(e.kind == "channel" for e, _ in path):
                via = " when the transistor switches on"
            for e in junctions:
                lit.add((e.comp, e.pins))
            if loads:
                for ld in loads:
                    if ld.info.get("inductive"):
                        if src.gpio and not any(e.kind == "channel" for e, _ in path):
                            add("error", "gpio_drives_motor", f"the {circuit.label(ld.comp)} is driven straight from "
                                f"{who}; a motor needs far more current than a pin gives and its kick-back can kill "
                                "the Arduino. Switch it with a transistor and add a flyback diode", [ld.comp])
                        if any(e.kind == "channel" for e, _ in path):
                            switched_loads.add(ld.comp)
                    cur = float(ld.info.get("current_ma", 0))
                    if src.gpio and src.limit_ma and cur > src.limit_ma and not any(e.kind == "channel" for e, _ in path):
                        sev = "error" if src.abs_ma and cur > src.abs_ma else "warning"
                        add(sev, "pin_overcurrent", f"the {circuit.label(ld.comp)} draws about {cur:g} mA from {who}, "
                            f"more than the {src.limit_ma:g} mA a pin should give", [ld.comp, str(src.pin)])
                continue
            if ohms == 0 and not variable:
                if not junctions:
                    add("error", "short_circuit", f"{who} reaches ground with nothing in between{via}: a short circuit",
                        [str(src.pin)] + sorted({e.comp for e, _ in path}))
                for e in junctions:
                    kind = e.info.get("kind")
                    if kind == "led":
                        add("error", "no_current_limit", f"the {circuit.label(e.comp)} gets current from {who} with no "
                            f"resistor in its path{via}; it would burn out. Put a resistor (220-330 Ω) in series", [e.comp])
                    elif kind == "base":
                        add("error", "no_base_resistor", f"the base of the {circuit.label(e.comp)} is driven from {who} "
                            "with no resistor; add about 1 kΩ between the pin and the base", [e.comp])
                    else:
                        add("error", "short_circuit", f"{who} reaches ground through the {circuit.label(e.comp)} alone"
                            f"{via}, which is close to a short", [e.comp])
                continue
            if ohms == 0 and variable:
                for e in junctions:
                    if e.info.get("kind") == "led":
                        add("warning", "variable_current_limit", f"the only thing limiting the {circuit.label(e.comp)}'s "
                            "current is a potentiometer that can be turned to 0 Ω; add a fixed resistor in series", [e.comp])
                continue
            amps = max(0.0, src.volts - vf) / ohms
            ma = amps * 1000
            for e in junctions:
                if e.info.get("kind") != "led":
                    continue
                if src.volts <= vf:
                    add("warning", "led_too_dim", f"the {circuit.label(e.comp)} needs about {vf:.1f} V in its path but "
                        f"the source is {src.volts:g} V; it will not light", [e.comp])
                elif ma > float(e.info.get("if_abs_ma", 30)):
                    add("error", "led_overcurrent", f"about {ma:.0f} mA would flow through the {circuit.label(e.comp)} "
                        f"({src.volts:g} V, {ohms:g} Ω); its limit is {e.info.get('if_abs_ma', 30)} mA. "
                        f"Use at least {_min_resistor(src.volts, vf, e.info.get('if_max_ma', 20))} Ω", [e.comp])
                elif ma > float(e.info.get("if_max_ma", 20)):
                    add("warning", "led_overcurrent", f"about {ma:.0f} mA would flow through the {circuit.label(e.comp)}, "
                        f"above its {e.info.get('if_max_ma', 20)} mA rating", [e.comp])
            if src.gpio and src.limit_ma and ma > src.limit_ma:
                sev = "error" if src.abs_ma and ma > src.abs_ma else "warning"
                add(sev, "pin_overcurrent", f"about {ma:.0f} mA would flow from {who}; an Arduino pin should give "
                    f"at most {src.limit_ma:g} mA ({src.abs_ma:g} mA absolute)", [str(src.pin)])

    for e in live:
        if e.kind == "junction" and e.info.get("kind") == "led" and (e.comp, e.pins) not in lit:
            if (e.comp, e.pins) in reversed_junctions:
                add("error", "led_reversed", f"the {circuit.label(e.comp)} is the wrong way round: its long leg "
                    f"({e.pins[0]}) must be on the side the current comes from", [e.comp])
            else:
                add("warning", "led_no_path", f"the {circuit.label(e.comp)} has no complete path from a supply or "
                    "output pin, through it, to ground, so it will not light", [e.comp])

    # ------------------------------------------------------- motors, flyback
    for cid in switched_loads:
        load = next(e for e in live if e.comp == cid and e.kind == "load")
        if not any(e.kind == "junction" and e.info.get("kind") == "diode" and {e.a, e.b} == {load.a, load.b} for e in live):
            add("warning", "no_flyback_diode", f"add a diode across the {circuit.label(cid)} (band toward the supply) to "
                "absorb its kick-back when the transistor switches off", [cid])

    # -------------------------------------------------------------- modules
    budget: Dict[int, float] = {}
    for ref in sorted(view.pins()):
        pd = circuit.pin_def(ref)
        part = circuit.part(ref.component)
        net = view.net_of[ref]
        if pd.role == "power_in" and not pd.optional:
            if net in supplies:
                v = supplies[net][0][1]
                lo, hi = pd.supply_v or (0, 1e9)
                if v > hi + 0.05:
                    add("error", "voltage_too_high", f"{pin_label(ref)} is on {v:g} V but takes at most {hi:g} V", [str(ref)])
                elif v < lo - 0.05:
                    add("warning", "voltage_too_low", f"{pin_label(ref)} is on {v:g} V but needs at least {lo:g} V; "
                        "it may not work", [str(ref)])
                el = part.electrical
                budget[net] = budget.get(net, 0.0) + float(el.get("peak_ma", el.get("current_ma", 0)))
            elif net in out_by_net:
                add("warning", "powered_from_pin", f"{pin_label(ref)} is powered from an output pin; connect it to "
                    "5V instead", [str(ref)])
            else:
                add("error", "unpowered", f"{pin_label(ref)} is not connected to a supply (5V)", [str(ref)])
        if pd.role == "ground" and not part.is_source:
            if net not in grounds:
                add("error", "no_ground", f"{pin_label(ref)} is not connected to ground (GND)", [str(ref)])
        if pd.role == "plus" and part.id == "capacitor_electrolytic":
            minus = view.net_of.get(PinRef(ref.component, "minus"))
            if net in grounds and minus in supplies:
                add("error", "capacitor_reversed", f"the {circuit.label(ref.component)} is backwards: its stripe "
                    "(minus) must go to ground", [ref.component])
            rating = circuit.components[ref.component].value("voltage")
            hi = max([supplies[n][0][1] for n in (net, minus) if n in supplies] or [0])
            if rating and hi > rating:
                add("error", "capacitor_voltage", f"the {circuit.label(ref.component)} is rated {rating:g} V but sits on "
                    f"{hi:g} V", [ref.component])
        if pd.role in ("i2c_sda", "i2c_scl"):
            cap = pd.role
            if not any("%s" % cap in circuit.pin_def(q).caps for q in view.nets[net].pins):
                want = ", ".join(sorted({f"{q.component}.{p.name}" for q in view.pins() for p in [circuit.pin_def(q)]
                                         if cap in p.caps}))
                add("error", "i2c_wrong_pin", f"{pin_label(ref)} must go to the Arduino's "
                    f"{'SDA' if cap == 'i2c_sda' else 'SCL'} pin ({want or 'A4/A5 on an Uno'})", [str(ref)])
    for net, ma in budget.items():
        ref, _ = supplies[net][0]
        limit = circuit.pin_def(ref).max_ma
        if limit and ma > limit:
            add("warning", "power_budget", f"the parts on {pin_label(ref)} can draw about {ma:.0f} mA at peak, more than "
                f"its {limit:g} mA; use a separate supply (with grounds joined)", [str(ref)])

    addresses: Dict[str, List[str]] = {}
    for cid in comps:
        c = circuit.components[cid]
        if c.part.electrical.get("i2c"):
            addresses.setdefault(str(c.params.get("address", "")).lower(), []).append(cid)
    for addr, ids in addresses.items():
        if addr and len(ids) > 1:
            add("error", "i2c_address_conflict", f"{', '.join(ids)} share the I2C address {addr}", ids)

    # ---------------------------------------------------- inputs and buttons
    for ref, mode in modes.items():
        if mode not in ("input", "input_pullup") or ref not in view.net_of:
            continue
        net = view.net_of[ref]
        switches = [e for e in live if e.kind == "switch" and net in (e.a, e.b)]
        if not switches:
            continue
        others = [e.b if e.a == net else e.a for e in switches]
        pulled = any(e.kind == "resistor" and not e.variable and net in (e.a, e.b) and
                     ((e.b if e.a == net else e.a) in grounds or (e.b if e.a == net else e.a) in supplies) for e in live)
        if mode == "input" and not pulled:
            add("warning", "floating_input", f"pin {ref.pin} floats while the button is up and will read random values; "
                "use pinMode(..., INPUT_PULLUP) with the button to GND, or add a 10 kΩ resistor to GND", [str(ref)])
        if mode == "input_pullup" and any(o in supplies for o in others):
            add("warning", "pullup_to_supply", f"pin {ref.pin} uses INPUT_PULLUP but its button goes to 5V, so the "
                "reading never changes; wire the button to GND instead", [str(ref)])

    # --------------------------------------------------------- shared ground
    def connected(cid: str) -> bool:
        return any(q.component != cid for r in view.pins() if r.component == cid
                   for q in view.nets[view.net_of[r]].pins)
    gnets = {cid: nets for cid, nets in ground_of_source.items() if connected(cid)}
    if len(gnets) > 1:
        sets = list(gnets.values())
        if not all(s & sets[0] for s in sets[1:]):
            add("error", "no_common_ground", "the grounds of " + " and ".join(circuit.label(c) for c in gnets) +
                " are not joined; signals between them need a common ground", sorted(gnets))

    # ------------------------------------------------------------- dangling
    for ref in sorted(view.pins()):
        pd = circuit.pin_def(ref)
        part = circuit.part(ref.component)
        if part.category == "mcu" or pd.optional or pd.role == "nc":
            continue
        net = view.nets[view.net_of[ref]]
        if all(q.component == ref.component for q in net.pins) and not _part_of_used_group(circuit, view, ref):
            add("warning", "dangling_pin", f"{pin_label(ref)} is not connected to anything", [str(ref)])
    return issues


def _part_of_used_group(circuit: Circuit, view: NetView, ref: PinRef) -> bool:
    """A push button's spare legs (1b next to 1a) are fine when the leg they are joined to is used,
    and so are the switched pair's legs when the other side of the switch is used."""
    part = circuit.part(ref.component)
    for group in part.internal:
        if ref.pin in group:
            return any(len({q.component for q in view.nets[view.net_of[PinRef(ref.component, part.pin(g).name)]].pins}) > 1
                       for g in group)
    return False


def _min_resistor(volts: float, vf: float, max_ma: float) -> int:
    ohms = (volts - vf) / (float(max_ma) / 1000.0)
    for std in (100, 150, 220, 330, 470, 680, 1000, 1500, 2200, 3300, 4700, 10000):
        if std >= ohms:
            return std
    return int(ohms)


__all__ = ["check_electrical", "infer_modes"]
