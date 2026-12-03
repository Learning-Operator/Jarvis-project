"""Read an Arduino sketch far enough to check it against the wiring.

This is a pattern reader, not a compiler. It finds pin numbers used by pinMode, digitalWrite,
digitalRead, analogWrite, analogRead, tone/noTone and Servo.attach, following simple constants
(``const int ledPin = 9;``, ``#define BUTTON 2``, ``int sensor = A0;``) and LED_BUILTIN.
Pins computed at run time (arrays, loops) are not followed; they are reported as unchecked.

    usage = read_sketch(sketch, uno_part)
    usage.modes        {"D13": "output", "D2": "input_pullup"}
    issues = check_firmware(circuit, physical_view)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from .library import PartDef
from .report import Issue

_CONST = re.compile(r"(?:^|[;{}\s])(?:static\s+)?(?:const\s+)?(?:unsigned\s+)?(?:int|byte|uint8_t|short|long|pin_size_t)\s+"
                    r"(\w+)\s*=\s*(A?\d+|LED_BUILTIN)\s*;")
_DEFINE = re.compile(r"#define\s+(\w+)\s+\(?\s*(A?\d+|LED_BUILTIN)\s*\)?")
_CALL = re.compile(r"\b(pinMode|digitalWrite|digitalRead|analogWrite|analogRead|tone|noTone)\s*\(\s*([^,()]+?)\s*([,)])"
                   r"\s*([A-Z_]+)?")
_ATTACH = re.compile(r"\b(\w+)\s*\.\s*attach\s*\(\s*([A-Za-z_]\w*|\d+)")
_SERIAL = re.compile(r"\bSerial\s*\.\s*begin\s*\(")
_WIRE = re.compile(r"\bWire\s*\.\s*begin\s*\(")
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


@dataclass
class SketchUsage:
    modes: Dict[str, str] = field(default_factory=dict)        # canonical pin -> output | input | input_pullup
    uses: Dict[str, Set[str]] = field(default_factory=dict)    # canonical pin -> {"digitalWrite", "analogRead", ...}
    unknown: List[str] = field(default_factory=list)           # pin expressions we could not resolve
    bad: List[str] = field(default_factory=list)               # numbers that are not pins of this board
    serial: bool = False
    i2c: bool = False
    has_setup: bool = False
    has_loop: bool = False

    def pins(self) -> Set[str]:
        return set(self.modes) | set(self.uses)

    def effective_mode(self, pin: str) -> Optional[str]:
        """What the pin does: output (incl. PWM, tone, servo), input, input_pullup, analog_in, or None."""
        if pin in self.modes:
            return self.modes[pin]
        u = self.uses.get(pin, set())
        if u & {"analogWrite", "tone", "attach", "digitalWrite"}:
            return "output"
        if "analogRead" in u:
            return "analog_in"
        if "digitalRead" in u:
            return "input"
        return None

    def to_dict(self) -> Dict[str, object]:
        return {"modes": dict(self.modes), "uses": {k: sorted(v) for k, v in self.uses.items()},
                "unknown": list(self.unknown), "bad": list(self.bad), "serial": self.serial, "i2c": self.i2c}


def read_sketch(sketch: str, board: PartDef) -> SketchUsage:
    text = _COMMENT.sub(" ", sketch)
    consts: Dict[str, str] = {"LED_BUILTIN": "13"}
    for m in list(_DEFINE.finditer(text)) + list(_CONST.finditer(text)):
        name, value = m.group(1), m.group(2)
        consts[name] = consts.get(value, value)
    out = SketchUsage(serial=bool(_SERIAL.search(text)), i2c=bool(_WIRE.search(text)),
                      has_setup=bool(re.search(r"\bvoid\s+setup\s*\(", text)),
                      has_loop=bool(re.search(r"\bvoid\s+loop\s*\(", text)))

    def resolve(expr: str) -> Optional[str]:
        value = consts.get(expr, expr)
        if not re.fullmatch(r"A?\d+", value):
            if expr not in out.unknown:
                out.unknown.append(expr)
            return None
        pd = board.pin(value)
        if pd is None or pd.role != "gpio":
            if value not in out.bad:
                out.bad.append(value)
            return None
        return pd.name

    for m in _CALL.finditer(text):
        fn, expr, mode = m.group(1), m.group(2), m.group(4)
        pin = resolve(expr)
        if pin is None:
            continue
        out.uses.setdefault(pin, set()).add(fn)
        if fn == "pinMode" and mode:
            out.modes[pin] = {"OUTPUT": "output", "INPUT": "input", "INPUT_PULLUP": "input_pullup"}.get(mode, mode.lower())
    for m in _ATTACH.finditer(text):
        if m.group(1) in ("Serial", "Wire"):
            continue
        pin = resolve(m.group(2))
        if pin is not None:
            out.uses.setdefault(pin, set()).add("attach")
    return out


def check_firmware(circuit, view, usage: Optional[SketchUsage] = None, step: Optional[int] = None) -> List[Issue]:
    """Does the sketch match the wiring? ``view`` is the NetView the checks run on."""
    fw = circuit.firmware
    if fw is None:
        return []
    from .model import PinRef

    board = circuit.part(fw.target)
    usage = usage or read_sketch(fw.sketch, board)
    if any(re.search(r"i2c|wire", lib, re.I) for lib in fw.libraries) or re.search(r"#include\s*<\w*I2C\w*\.h>", fw.sketch):
        usage.i2c = True                     # LiquidCrystal_I2C and friends start Wire themselves
    issues: List[Issue] = []
    add = lambda sev, code, msg, subj: issues.append(Issue(sev, code, msg, step, subj))
    if not usage.has_setup or not usage.has_loop:
        add("error", "sketch_incomplete", "the sketch needs both void setup() and void loop()", [fw.target])
    for value in usage.bad:
        add("error", "no_such_pin", f"the sketch uses pin {value}, which the {board.name} does not have as an I/O pin", [fw.target])
    for expr in usage.unknown:
        add("warning", "pin_unchecked", f"could not tell which pin {expr!r} is, so its use is not checked", [fw.target])

    def wired(pin: str) -> bool:
        net = view.net(PinRef(fw.target, pin))
        return net is not None and len(net.pins) > 1 + _internal_mates(board, pin)

    for pin in sorted(usage.pins()):
        pd = board.pin(pin)
        uses = usage.uses.get(pin, set())
        if "analogWrite" in uses and "pwm" not in pd.caps:
            pwm = ", ".join(p.name for p in board.pins if "pwm" in p.caps)
            add("error", "not_pwm", f"analogWrite on {pin}, which cannot do PWM on the {board.name} (PWM pins: {pwm})",
                [f"{fw.target}.{pin}"])
        if "analogRead" in uses and "analog_in" not in pd.caps:
            add("error", "not_analog", f"analogRead on {pin}, which is not an analog input (use A0-A5)", [f"{fw.target}.{pin}"])
        if uses & {"digitalWrite", "digitalRead", "pinMode"} and "digital" not in pd.caps:
            add("error", "analog_only", f"{pin} on the {board.name} is analog input only; digital use does not work",
                [f"{fw.target}.{pin}"])
        if "digitalWrite" in uses and pin not in usage.modes and not uses & {"analogWrite"}:
            add("warning", "no_pinmode", f"{pin} is written with digitalWrite but never set with pinMode(..., OUTPUT)",
                [f"{fw.target}.{pin}"])
        if not wired(pin):
            add("warning", "pin_not_wired", f"the sketch uses {pin}, but nothing is wired to it", [f"{fw.target}.{pin}"])
    for ref in sorted(circuit.used_pins()):
        if ref.component != fw.target:
            continue
        pd = board.pin(ref.pin)
        if pd.role == "gpio" and ref.pin not in usage.pins() and not _bus_pin(pd, usage) and wired(ref.pin):
            add("warning", "pin_not_used", f"{ref.pin} is wired but the sketch never uses it", [str(ref)])
    if usage.serial:
        for pin in ("D0", "D1"):
            if board.pin(pin) and wired(pin):
                add("warning", "serial_pin", f"{pin} is wired, but the sketch uses Serial, which shares it "
                                             "(it also gets in the way of uploading)", [f"{fw.target}.{pin}"])
    i2c_parts = [cid for cid, c in circuit.components.items() if c.part.electrical.get("i2c")]
    if i2c_parts and not usage.i2c:
        add("warning", "i2c_not_started", "an I2C part is wired but the sketch never calls Wire.begin() or uses a library for it",
            i2c_parts)
    return issues


def _internal_mates(board: PartDef, pin: str) -> int:
    for g in board.internal:
        if pin in g:
            return len(g) - 1
    return 0


def _bus_pin(pd, usage: SketchUsage) -> bool:
    return usage.i2c and bool({"i2c_sda", "i2c_scl"} & set(pd.caps))


__all__ = ["SketchUsage", "read_sketch", "check_firmware"]
