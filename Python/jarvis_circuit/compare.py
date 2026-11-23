"""Compare what someone actually built with what a step should have built, by connections.

    observed = {"placements": {"R1": {"1": "a12", "2": "a16"}, "LED1": {"anode": "b16", "cathode": "b17"}},
                "wires": [{"from": "U1.D13", "to": "c12"}, {"from": "a17", "to": "t-17"}]}
    result = compare(circuit, step=4, observed=observed)
    result.status          # correct | in_progress | incorrect

Holes do not have to match the plan: a layout is right when it joins the same pins. Findings:
  missing_part        a part this step needs is not seen
  extra_part          a part that should not be there yet (or at all)
  reversed            a polarised part (LED, diode, capacitor...) turned around
  wrong_connection    pins of different nets joined (a leg in the wrong column)
  wrong_pin           a wire on an Arduino pin the plan does not use (often the neighbour of the right one)
  missing_connection  pins that should be joined by now but are not (not finished, or a wire is missing)
  unsafe              an electrical error in what was built (short circuit, LED without resistor, ...)
The observation can come from a vision model, or from the person describing their board.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from .connectivity import differences, intended, physical, present
from .erc import check_electrical
from .library import CircuitFormatError, parse_hole
from .model import Circuit, Layout, PinRef, Placement, Wire

UNSAFE = ("short_circuit", "supply_conflict", "driver_conflict", "no_current_limit", "no_base_resistor",
          "gpio_drives_motor", "voltage_too_high", "capacitor_reversed")


@dataclass
class Finding:
    code: str
    message: str
    subject: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message, "subject": list(self.subject)}


@dataclass
class Comparison:
    status: str
    step: int
    findings: List[Finding] = field(default_factory=list)
    holes_differ: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "step": self.step, "findings": [f.to_dict() for f in self.findings],
                "holes_differ": self.holes_differ}

    def to_text(self) -> str:
        if not self.findings:
            extra = " (in different holes than planned, but joined the same way)" if self.holes_differ else ""
            return f"Step {self.step}: {self.status}{extra}."
        return f"Step {self.step}: {self.status}. " + " ".join(f.message for f in self.findings)


def observed_layout(circuit: Circuit, observed: Dict[str, Any]) -> Layout:
    if not isinstance(observed, dict):
        raise CircuitFormatError("observed: expected {\"placements\": {...}, \"wires\": [...]}")
    layout = Layout()
    placements = observed.get("placements") or {}
    if isinstance(placements, list):
        placements = {p.get("component"): p.get("pins") for p in placements if isinstance(p, dict)}
    for cid, pins in placements.items():
        if cid not in circuit.components:
            raise CircuitFormatError(f"observed.placements: no component {cid!r} in this circuit")
        part = circuit.part(cid)
        if not isinstance(pins, dict):
            raise CircuitFormatError(f"observed.placements.{cid}: expected {{pin: hole}}")
        holes = {}
        for pin, hole in pins.items():
            pd = part.pin(pin)
            if pd is None:
                raise CircuitFormatError(f"observed.placements.{cid}: no pin {pin!r}")
            holes[pd.name] = parse_hole(hole, f"observed.placements.{cid}.{pin}")
        layout.placements[cid] = Placement(cid, holes)
    for i, w in enumerate(observed.get("wires") or []):
        where = f"observed.wires[{i}]"
        layout.wires.append(Wire(w.get("id") or f"O{i + 1}", circuit.parse_endpoint(w.get("from"), f"{where}.from"),
                                 circuit.parse_endpoint(w.get("to"), f"{where}.to"), w.get("color", "")))
    return layout


def compare(circuit: Circuit, step: int, observed: Dict[str, Any]) -> Comparison:
    if not circuit.steps:
        raise ValueError("the circuit has no steps")
    if not 1 <= step <= len(circuit.steps):
        raise ValueError(f"step must be 1 to {len(circuit.steps)}")
    layout = observed_layout(circuit, observed)
    seen_parts = set(layout.placements) | {e.pin.component for w in layout.wires for e in (w.a, w.b) if e.pin}
    seen_parts |= set(observed.get("components") or [])

    expected_comps, _ = present(circuit, step)
    built = copy.copy(circuit)
    built.layout = layout
    built.steps = []
    actual = physical(built)
    want = physical(circuit, step)

    result = Comparison(status="correct", step=step)
    add = lambda code, msg, subj: result.findings.append(Finding(code, msg, subj))
    # off-board parts (the Arduino) are there whether or not the camera names them
    offboard = {cid for cid in circuit.components if not circuit.part(cid).onboard}
    seen_parts |= offboard & expected_comps

    onboard_expected = {c for c in expected_comps if circuit.part(c).onboard}
    missing_parts = sorted(onboard_expected - set(layout.placements))
    for cid in missing_parts:
        add("missing_part", f"The {circuit.label(cid)} is not on the board yet.", [cid])
    for cid in sorted(set(layout.placements) - expected_comps):
        add("extra_part", f"The {circuit.label(cid)} is on the board but is not part of this step yet.", [cid])

    pins: Set[PinRef] = {p for p in want.pins() if p.component in seen_parts and p.component in expected_comps}
    pins |= {p for p in actual.pins() if p.component in offboard & seen_parts}
    # Joining pins a later step joins anyway is early, not wrong: "unintended" is judged against the
    # finished design, "missing" against what this step should have.
    final = intended(circuit)
    early_ok = differences(final, actual, pins, check_missing=False)
    diff = differences(want, actual, pins)
    diff.unintended = early_ok.unintended

    reversed_parts = []
    for cid in sorted(set(layout.placements) & expected_comps):
        part = circuit.part(cid)
        if not part.polarized or len(layout.placements[cid].pins) != 2:
            continue
        (p1, h1), (p2, h2) = layout.placements[cid].pins.items()
        swapped = copy.copy(built)
        swapped.layout = Layout(placements={**layout.placements, cid: Placement(cid, {p1: h2, p2: h1})},
                                wires=layout.wires)
        fixed = physical(swapped)
        if not differences(final, fixed, pins, check_missing=False).unintended and \
                not differences(want, fixed, pins).missing and not diff.same:
            reversed_parts.append(cid)
            add("reversed", f"The {circuit.label(cid)} is the wrong way round: swap its legs "
                            f"({p1} and {p2}).", [cid])
    if not reversed_parts:
        for names, refs in diff.unintended:
            add("wrong_connection", f"{' and '.join(names)} are joined but must stay separate: "
                + ", ".join(circuit.describe_pin(r) for r in refs) + ".", names)
        mcu_pins = {p for p in actual.pins() if circuit.part(p.component).category == "mcu"}
        for ref in sorted(mcu_pins):
            net = actual.net(ref)
            if net is None or ref in set(circuit.used_pins()) or circuit.pin_def(ref).role in ("ground",):
                continue
            if any(q.component != ref.component for q in net.pins):
                planned = sorted({str(p.pin) for n in circuit.nets for p in n.pins
                                  if p.component == ref.component and any(q in n.pins for q in net.pins)})
                hint = f" The plan uses {', '.join(planned)} here." if planned else ""
                add("wrong_pin", f"A wire goes to {circuit.describe_pin(ref)}, which the plan does not use.{hint}",
                    [str(ref)])
        for name, refs in diff.missing:
            add("missing_connection", ", ".join(circuit.describe_pin(r) for r in refs) +
                f" should be connected to net {name} by now.", [name])

    for issue in check_electrical(circuit, actual, None):
        if issue.code in UNSAFE and issue.severity == "error":
            add("unsafe", issue.message[0].upper() + issue.message[1:] + ".", issue.subject)

    wrong = {"reversed", "wrong_connection", "wrong_pin", "unsafe", "extra_part"}
    codes = {f.code for f in result.findings}
    if codes & wrong:
        result.status = "incorrect"
    elif codes:
        result.status = "in_progress"
    planned = circuit.layout.placements if circuit.layout else {}
    result.holes_differ = any(cid in planned and planned[cid].pins != pl.pins for cid, pl in layout.placements.items())
    return result


__all__ = ["Finding", "Comparison", "compare", "observed_layout"]
