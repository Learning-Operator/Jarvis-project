"""The circuit model: what a wiring or Arduino project is, in three layers.

    Component   one physical part (R1, LED1, U1), pointing at a library part by id, with its values
    Net         which pins are electrically joined: the *intended* circuit (a hyperedge over pins)
    Layout      how it is built: each on-board leg's breadboard hole, and every jumper wire
    Step        which parts and wires are added in this step (or: power on, upload, test)
    Firmware    the Arduino sketch, checked against the wiring

The nets say what the circuit *is*; the layout says where things go. Code derives the nets the
layout actually makes (``connectivity``) and compares them with the intended ones, so a wrong
hole shows up as a wrong connection, and a different but equivalent hole is not a mistake.
A circuit without a layout gets one from ``layout.complete`` (deterministic auto-placement).

JSON (schema "jarvis.circuit/1"):

    {"id": "blink", "name": "Blink an LED", "board": "breadboard_half",
     "components": [{"id": "U1", "type": "arduino_uno"},
                    {"id": "R1", "type": "resistor", "params": {"resistance": "220"}},
                    {"id": "LED1", "type": "led", "params": {"color": "red"}}],
     "nets": [{"name": "LED_DRIVE", "pins": ["U1.D13", "R1.1"]},
              {"name": "LED_ANODE", "pins": ["R1.2", "LED1.anode"]},
              {"name": "GND", "pins": ["LED1.cathode", "U1.GND"]}],
     "layout": {"placements": [{"component": "R1", "pins": {"1": "a5", "2": "a9"}}, ...],
                "wires": [{"id": "W1", "from": "U1.D13", "to": "b5", "color": "yellow"}]},
     "steps": [{"title": "Place the resistor", "instruction": "...", "place": ["R1"], "wires": []}, ...],
     "firmware": {"target": "U1", "sketch": "void setup() {...}"},
     "behaviour": "The LED blinks once a second."}
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .library import (
    BoardDef, CircuitFormatError, Hole, Library, PartDef, PinDef, default_library, format_value, looks_like_hole,
    parse_hole, parse_value,
)

SCHEMA = "jarvis.circuit/1"
STEP_KINDS = ("build", "power", "upload", "test")
MAX_COMPONENTS = 40
MAX_STEPS = 40
_REF = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
WIRE_COLORS = ("red", "black", "yellow", "green", "blue", "orange", "white", "purple", "brown", "grey")


def _text(d: Dict[str, Any], key: str, where: str, required: bool = False) -> str:
    v = d.get(key)
    if v is None:
        v = ""
    if not isinstance(v, str):
        raise CircuitFormatError(f"{where}{key}: expected text")
    v = v.strip()
    if required and not v:
        raise CircuitFormatError(f"{where}{key}: must not be empty")
    return v


def _texts(d: Dict[str, Any], key: str, where: str) -> List[str]:
    v = d.get(key) or []
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise CircuitFormatError(f"{where}{key}: expected a list of text")
    return [x.strip() for x in v if x.strip()]


def _objects(d: Dict[str, Any], key: str, where: str) -> List[Dict[str, Any]]:
    v = d.get(key) or []
    if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
        raise CircuitFormatError(f"{where}{key}: expected a list of objects")
    return v


@dataclass(frozen=True, order=True)
class PinRef:
    component: str
    pin: str            # the library's canonical pin name

    def __str__(self) -> str:
        return f"{self.component}.{self.pin}"


@dataclass
class Component:
    id: str
    type: str
    params: Dict[str, str]
    part: PartDef

    def value(self, name: str) -> Optional[float]:
        raw = self.params.get(name)
        if raw is None:
            return None
        try:
            return parse_value(raw, f"{self.id}.{name}")
        except CircuitFormatError:
            return None

    @property
    def label(self) -> str:
        """'220 Ω resistor', 'red LED', 'Arduino Uno'."""
        text = self.part.label or self.part.name

        def fill(m: "re.Match[str]") -> str:
            key = m.group(1)
            raw = self.params.get(key, "")
            unit = (self.part.params.get(key) or {}).get("unit")
            if unit and raw:
                try:
                    return format_value(parse_value(raw), unit)
                except CircuitFormatError:
                    return str(raw)
            return str(raw)
        return re.sub(r"\{(\w+)\}", fill, text).strip()

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"id": self.id, "type": self.type}
        if self.params:
            out["params"] = dict(self.params)
        return out


@dataclass
class Net:
    name: str
    pins: List[PinRef]

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "pins": [str(p) for p in self.pins]}


@dataclass(frozen=True)
class Endpoint:
    """One end of a wire: a breadboard hole, or a pin of an off-board part (an Arduino header)."""
    hole: Optional[Hole] = None
    pin: Optional[PinRef] = None

    def __str__(self) -> str:
        return str(self.hole) if self.hole is not None else str(self.pin)


@dataclass
class Wire:
    id: str
    a: Endpoint
    b: Endpoint
    color: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out = {"id": self.id, "from": str(self.a), "to": str(self.b)}
        if self.color:
            out["color"] = self.color
        return out


@dataclass
class Placement:
    component: str
    pins: Dict[str, Hole]          # canonical pin name -> hole

    def to_dict(self) -> Dict[str, Any]:
        return {"component": self.component, "pins": {p: str(h) for p, h in self.pins.items()}}


@dataclass
class Layout:
    placements: Dict[str, Placement] = field(default_factory=dict)
    wires: List[Wire] = field(default_factory=list)
    auto: bool = False                # made by layout.complete, not written by hand or a model

    def wire(self, wid: str) -> Optional[Wire]:
        return next((w for w in self.wires if w.id == wid), None)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"placements": [p.to_dict() for p in self.placements.values()],
                               "wires": [w.to_dict() for w in self.wires]}
        if self.auto:
            out["auto"] = True
        return out


@dataclass
class Step:
    index: int
    title: str
    instruction: str
    kind: str = "build"
    place: List[str] = field(default_factory=list)
    wires: List[str] = field(default_factory=list)
    expected_result: str = ""
    common_mistakes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"index": self.index, "title": self.title, "instruction": self.instruction,
                               "kind": self.kind, "place": list(self.place), "wires": list(self.wires)}
        if self.expected_result:
            out["expected_result"] = self.expected_result
        if self.common_mistakes:
            out["common_mistakes"] = list(self.common_mistakes)
        return out


@dataclass
class Firmware:
    target: str
    sketch: str
    libraries: List[str] = field(default_factory=list)
    language: str = "arduino"

    def to_dict(self) -> Dict[str, Any]:
        return {"target": self.target, "language": self.language, "sketch": self.sketch,
                "libraries": list(self.libraries)}


@dataclass
class Circuit:
    id: str
    name: str
    components: Dict[str, Component]
    nets: List[Net]
    board: Optional[BoardDef] = None
    layout: Optional[Layout] = None
    steps: List[Step] = field(default_factory=list)
    firmware: Optional[Firmware] = None
    description: str = ""
    behaviour: str = ""
    tools: List[str] = field(default_factory=list)
    safety_notes: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    library: Library = field(default_factory=default_library, repr=False)

    # ------------------------------------------------------------ helpers

    def part(self, cid: str) -> PartDef:
        return self.components[cid].part

    def pin_def(self, ref: PinRef) -> PinDef:
        pd = self.part(ref.component).pin(ref.pin)
        assert pd is not None
        return pd

    def label(self, cid: str) -> str:
        c = self.components[cid]
        return f"{c.label} ({cid})"

    def describe_pin(self, ref: PinRef) -> str:
        """'Arduino Uno pin D13', 'red LED (LED1) anode (long leg)', '220 Ω resistor (R1) leg 1'."""
        c = self.components[ref.component]
        pd = self.pin_def(ref)
        if c.part.category == "mcu":
            return f"{c.label} pin {pd.name}"
        hint = ""
        if "long" in pd.aliases:
            hint = " (long leg)"
        elif "short" in pd.aliases:
            hint = " (short leg)"
        name = f"leg {pd.name}" if pd.name.isdigit() else pd.name
        return f"{self.label(ref.component)} {name}{hint}"

    def parse_pin(self, text: Any, where: str) -> PinRef:
        if not isinstance(text, str) or "." not in text:
            raise CircuitFormatError(f"{where}: expected \"<component>.<pin>\" such as \"R1.1\" or \"U1.D9\" (got {text!r})")
        cid, pin = text.strip().split(".", 1)
        comp = self.components.get(cid)
        if comp is None:
            raise CircuitFormatError(f"{where}: no component {cid!r} (components: {', '.join(self.components)})")
        pd = comp.part.pin(pin)
        if pd is None:
            raise CircuitFormatError(f"{where}: {comp.part.name} {cid} has no pin {pin!r}; its pins are "
                                     f"{', '.join(comp.part.pin_names())}")
        return PinRef(cid, pd.name)

    def parse_endpoint(self, text: Any, where: str) -> Endpoint:
        if looks_like_hole(text):
            return Endpoint(hole=parse_hole(text, where))
        return Endpoint(pin=self.parse_pin(text, where))

    def net_of(self, ref: PinRef) -> Optional[Net]:
        return next((n for n in self.nets if ref in n.pins), None)

    def used_pins(self) -> List[PinRef]:
        return [p for n in self.nets for p in n.pins]

    def step_index_of_component(self, cid: str) -> Optional[int]:
        return next((s.index for s in self.steps if cid in s.place), None)

    def bill_of_materials(self) -> List[Dict[str, Any]]:
        rows: Dict[str, Dict[str, Any]] = {}
        for c in self.components.values():
            key = c.label
            row = rows.setdefault(key, {"name": key, "type": c.type, "count": 0, "ids": []})
            row["count"] += 1
            row["ids"].append(c.id)
        out = list(rows.values())
        if self.board is not None:
            out.append({"name": self.board.name, "type": self.board.id, "count": 1, "ids": []})
        if self.layout and self.layout.wires:
            out.append({"name": "jumper wire", "type": "jumper_wire", "count": len(self.layout.wires), "ids": []})
        return out

    # -------------------------------------------------------- (de)serialise

    @classmethod
    def from_dict(cls, d: Any, library: Optional[Library] = None) -> "Circuit":
        if not isinstance(d, dict):
            raise CircuitFormatError("expected a JSON object at the top level")
        lib = library or default_library()
        raw_components = _objects(d, "components", "")
        if not raw_components:
            raise CircuitFormatError("components: needs at least one component")
        if len(raw_components) > MAX_COMPONENTS:
            raise CircuitFormatError(f"components: at most {MAX_COMPONENTS}")
        components: Dict[str, Component] = {}
        for i, c in enumerate(raw_components):
            where = f"components[{i}]."
            cid = c.get("id")
            if not isinstance(cid, str) or not _REF.match(cid):
                raise CircuitFormatError(f"{where}id: expected a short reference such as R1, LED1 or U1 (got {cid!r})")
            if cid in components:
                raise CircuitFormatError(f"{where}id: {cid!r} is used twice")
            ptype = c.get("type")
            part = lib.part(ptype) if isinstance(ptype, str) else None
            if part is None:
                raise CircuitFormatError(f"{where}type: unknown part {ptype!r}; known parts: {', '.join(sorted(lib.parts))}")
            components[cid] = Component(cid, ptype, _params(part, c.get("params"), f"{where}params."), part)

        circuit = cls(id=_text(d, "id", "") or "circuit", name=_text(d, "name", "") or "Circuit",
                      components=components, nets=[], library=lib)
        circuit.description = _text(d, "description", "")
        circuit.behaviour = _text(d, "behaviour", "") or _text(d, "behavior", "")
        circuit.tools = _texts(d, "tools", "")
        circuit.safety_notes = _texts(d, "safety_notes", "")
        circuit.assumptions = _texts(d, "assumptions", "")
        meta = d.get("meta") or {}
        if not isinstance(meta, dict):
            raise CircuitFormatError("meta: expected an object")
        circuit.meta = dict(meta)

        # nets
        owner: Dict[PinRef, str] = {}
        names = set()
        for i, n in enumerate(_objects(d, "nets", "")):
            where = f"nets[{i}]."
            name = _text(n, "name", where) or f"N{i + 1}"
            if name in names:
                raise CircuitFormatError(f"{where}name: {name!r} is used twice; merge the two nets")
            names.add(name)
            raw_pins = n.get("pins")
            if not isinstance(raw_pins, list) or len(raw_pins) < 2:
                raise CircuitFormatError(f"{where}pins: a net joins at least two pins")
            pins: List[PinRef] = []
            for j, p in enumerate(raw_pins):
                ref = circuit.parse_pin(p, f"{where}pins[{j}]")
                if ref in owner and owner[ref] != name:
                    raise CircuitFormatError(f"{where}pins[{j}]: {ref} is already in net {owner[ref]!r}; "
                                             "a pin belongs to one net, so merge them")
                if ref not in pins:
                    pins.append(ref)
                owner[ref] = name
            circuit.nets.append(Net(name, pins))
        if not circuit.nets:
            raise CircuitFormatError("nets: needs at least one net (which pins are joined)")

        # board
        board = d.get("board", "auto")
        if isinstance(board, dict):
            board = board.get("type") or board.get("id")
        if board in (None, "none", ""):
            circuit.board = None
        elif board == "auto":
            circuit.board = lib.board("breadboard_half") if any(c.part.onboard for c in components.values()) else None
        else:
            circuit.board = lib.board(str(board))
            if circuit.board is None:
                raise CircuitFormatError(f"board: unknown board {board!r}; known: {', '.join(sorted(lib.boards))} or \"none\"")
        if circuit.board is None:
            onboard = [cid for cid, c in components.items() if c.part.onboard]
            if onboard and d.get("layout"):
                raise CircuitFormatError(f"board: {', '.join(onboard)} must sit on a breadboard, but board is \"none\"")

        # layout
        if d.get("layout"):
            circuit.layout = _layout(circuit, d["layout"])

        # firmware
        fw = d.get("firmware")
        if fw:
            if not isinstance(fw, dict):
                raise CircuitFormatError("firmware: expected an object with a \"sketch\"")
            mcus = [cid for cid, c in components.items() if c.part.category == "mcu"]
            target = _text(fw, "target", "firmware.") or (mcus[0] if mcus else "")
            if target not in components or components[target].part.category != "mcu":
                raise CircuitFormatError(f"firmware.target: must be the Arduino's id ({', '.join(mcus) or 'none in this circuit'})")
            circuit.firmware = Firmware(target=target, sketch=_text(fw, "sketch", "firmware.", required=True),
                                        libraries=_texts(fw, "libraries", "firmware."),
                                        language=_text(fw, "language", "firmware.") or "arduino")

        # steps
        raw_steps = _objects(d, "steps", "")
        if len(raw_steps) > MAX_STEPS:
            raise CircuitFormatError(f"steps: at most {MAX_STEPS}")
        for i, s in enumerate(raw_steps):
            where = f"steps[{i}]."
            kind = _text(s, "kind", where) or "build"
            if kind not in STEP_KINDS:
                raise CircuitFormatError(f"{where}kind: must be one of {', '.join(STEP_KINDS)}")
            place = _texts(s, "place", where)
            for cid in place:
                if cid not in components:
                    raise CircuitFormatError(f"{where}place: no component {cid!r}")
            wires = _texts(s, "wires", where)
            for wid in wires:
                if circuit.layout is None or circuit.layout.wire(wid) is None:
                    raise CircuitFormatError(f"{where}wires: no wire {wid!r} in the layout")
            circuit.steps.append(Step(index=i + 1, title=_text(s, "title", where) or f"Step {i + 1}",
                                      instruction=_text(s, "instruction", where, required=True), kind=kind,
                                      place=place, wires=wires, expected_result=_text(s, "expected_result", where),
                                      common_mistakes=_texts(s, "common_mistakes", where)))
        if circuit.steps:
            seen: Dict[str, int] = {}
            for s in circuit.steps:
                for cid in s.place:
                    if cid in seen:
                        raise CircuitFormatError(f"steps[{s.index - 1}].place: {cid} is already placed in step {seen[cid]}")
                    seen[cid] = s.index
        return circuit

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "schema": SCHEMA, "id": self.id, "name": self.name, "description": self.description,
            "board": self.board.id if self.board else "none",
            "components": [c.to_dict() for c in self.components.values()],
            "nets": [n.to_dict() for n in self.nets],
        }
        if self.layout is not None:
            out["layout"] = self.layout.to_dict()
        if self.steps:
            out["steps"] = [s.to_dict() for s in self.steps]
        if self.firmware is not None:
            out["firmware"] = self.firmware.to_dict()
        for key in ("behaviour",):
            if getattr(self, key):
                out[key] = getattr(self, key)
        for key in ("tools", "safety_notes", "assumptions"):
            out[key] = list(getattr(self, key))
        if self.meta:
            out["meta"] = dict(self.meta)
        return out


def _params(part: PartDef, raw: Any, where: str) -> Dict[str, str]:
    raw = raw or {}
    if not isinstance(raw, dict):
        raise CircuitFormatError(f"{where[:-1]}: expected an object")
    out: Dict[str, str] = {}
    for key, value in raw.items():
        name = key
        if key not in part.params and key == "value":
            unit_params = [k for k, v in part.params.items() if v.get("unit")]
            if unit_params:
                name = unit_params[0]
        if name not in part.params:
            continue            # extra descriptive fields (a part number, a note) are kept out of the model
        spec = part.params[name]
        text = str(value).strip() if not isinstance(value, str) else value.strip()
        if spec.get("unit"):
            parse_value(text, f"{where}{name}")
        out[name] = text
    for name, spec in part.params.items():
        if name not in out:
            if spec.get("required"):
                raise CircuitFormatError(f"{where}{name}: a {part.name} needs a {name}")
            if spec.get("default") is not None:
                out[name] = str(spec["default"])
    return out


def _layout(circuit: Circuit, raw: Any) -> Layout:
    if not isinstance(raw, dict):
        raise CircuitFormatError("layout: expected an object with placements and wires")
    if circuit.board is None and raw.get("placements"):
        raise CircuitFormatError("layout.placements: there is no breadboard in this circuit")
    layout = Layout(auto=bool(raw.get("auto")))
    for i, p in enumerate(_objects(raw, "placements", "layout.")):
        where = f"layout.placements[{i}]."
        cid = p.get("component")
        if cid not in circuit.components:
            raise CircuitFormatError(f"{where}component: no component {cid!r}")
        part = circuit.part(cid)
        if not part.onboard:
            raise CircuitFormatError(f"{where}component: {part.name} {cid} does not go on the breadboard; "
                                     "connect its pins with wires instead")
        if cid in layout.placements:
            raise CircuitFormatError(f"{where}component: {cid} is placed twice")
        pins = p.get("pins")
        if not isinstance(pins, dict):
            raise CircuitFormatError(f"{where}pins: expected {{\"<pin>\": \"<hole>\"}}")
        holes: Dict[str, Hole] = {}
        for name, hole in pins.items():
            pd = part.pin(name)
            if pd is None:
                raise CircuitFormatError(f"{where}pins: {part.name} has no pin {name!r}")
            holes[pd.name] = parse_hole(hole, f"{where}pins.{name}")
        legs = {pin for pin, _, _ in part.leg_layout()}
        missing = sorted(legs - set(holes))
        if missing:
            raise CircuitFormatError(f"{where}pins: no hole given for {', '.join(missing)}")
        layout.placements[cid] = Placement(cid, holes)
    ids = set()
    for i, w in enumerate(_objects(raw, "wires", "layout.")):
        where = f"layout.wires[{i}]."
        wid = _text(w, "id", where) or f"W{i + 1}"
        if wid in ids:
            raise CircuitFormatError(f"{where}id: {wid!r} is used twice")
        ids.add(wid)
        a = circuit.parse_endpoint(w.get("from"), f"{where}from")
        b = circuit.parse_endpoint(w.get("to"), f"{where}to")
        for e in (a, b):
            if e.pin is not None and circuit.part(e.pin.component).onboard:
                raise CircuitFormatError(f"{where}: {e.pin.component} sits on the breadboard; end the wire in a hole "
                                         "of the same column instead of on its pin")
        layout.wires.append(Wire(wid, a, b, _text(w, "color", where)))
    return layout


__all__ = ["SCHEMA", "STEP_KINDS", "WIRE_COLORS", "PinRef", "Component", "Net", "Endpoint", "Wire", "Placement",
           "Layout", "Step", "Firmware", "Circuit"]
