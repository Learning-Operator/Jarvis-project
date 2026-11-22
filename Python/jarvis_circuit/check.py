"""Check a circuit: the layout against the design, the design against electrical rules, the sketch
against the wiring. Each problem is reported once, at the first step where it appears.

    report = check_circuit(circuit)            # circuit already completed (layout + steps)
    report.ok, report.summary()

Layout problems (per step):
  off_board            a leg or wire end outside the board
  hole_taken           two legs or wire ends in one hole
  wrong_connection     the layout joins pins of different nets (a leg in the wrong column)
  missing_connection   (at the end) pins of one net that the layout never joins
  unplaced             a part that goes on the board has no holes
Design problems: unused_component, plus everything in erc.py and firmware.py, checked on the
nets the finished layout really makes, at the step where power is first applied.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .connectivity import NetView, differences, intended, physical, present
from .erc import check_electrical, infer_modes
from .firmware import SketchUsage, check_firmware, read_sketch
from .model import Circuit, PinRef
from .report import Issue, Report


def power_step(circuit: Circuit) -> Optional[int]:
    """The step where the circuit is first powered: an upload or power step, else the last build step."""
    for s in circuit.steps:
        if s.kind in ("power", "upload", "test"):
            return s.index
    return circuit.steps[-1].index if circuit.steps else None


def sketch_usage(circuit: Circuit) -> Optional[SketchUsage]:
    if circuit.firmware is None:
        return None
    return read_sketch(circuit.firmware.sketch, circuit.part(circuit.firmware.target))


def pin_modes(circuit: Circuit, view: NetView, usage: Optional[SketchUsage] = None) -> Dict[PinRef, str]:
    usage = usage if usage is not None else sketch_usage(circuit)
    if usage is None:
        return infer_modes(circuit, view)
    target = circuit.firmware.target
    modes = {}
    for pin in usage.pins():
        mode = usage.effective_mode(pin)
        if mode:
            modes[PinRef(target, pin)] = mode
    if usage.unknown:      # some pins we could not read: guess those from the wiring
        for ref, mode in infer_modes(circuit, view).items():
            modes.setdefault(ref, mode)
    return modes


def _describe(circuit: Circuit, refs: List[PinRef]) -> str:
    return ", ".join(circuit.describe_pin(r) for r in refs)


def check_layout(circuit: Circuit, report: Report) -> None:
    layout = circuit.layout
    if layout is None:
        return
    board = circuit.board
    for cid, c in circuit.components.items():
        if c.part.onboard and cid not in layout.placements:
            report.add(Issue("error", "unplaced", f"the {circuit.label(cid)} goes on the breadboard but has no holes",
                             circuit.step_index_of_component(cid), [cid]))
    if circuit.steps:
        listed = {w for s in circuit.steps for w in s.wires}
        for w in layout.wires:
            if w.id not in listed:
                report.add(Issue("warning", "wire_not_in_steps", f"wire {w.id} is never added in a step", None, [w.id]))
        placed = {c for s in circuit.steps for c in s.place}
        for cid, c in circuit.components.items():
            if c.part.onboard and cid not in placed:
                report.add(Issue("warning", "not_in_steps", f"no step places the {circuit.label(cid)}", None, [cid]))

    design = intended(circuit)
    steps = [s.index for s in circuit.steps] or [None]
    for k in steps:
        comps, wires = present(circuit, k)
        holes: Dict[str, str] = {}
        items = [(f"{cid}.{pin}", h) for cid in sorted(comps) if cid in layout.placements
                 for pin, h in layout.placements[cid].pins.items()]
        items += [(w.id, e.hole) for w in wires for e in (w.a, w.b) if e.hole is not None]
        for who, h in items:
            if board is not None and not board.contains(h):
                report.add(Issue("error", "off_board", f"{who} is in {h}, which is not on the {board.name}", k, [who]))
            if h.name in holes and holes[h.name] != who:
                report.add(Issue("error", "hole_taken", f"{who} and {holes[h.name]} are both in hole {h}", k,
                                 sorted([who, holes[h.name]])))
            holes.setdefault(h.name, who)
        built = physical(circuit, k)
        pins = {p for p in built.pins() if p.component in comps}
        diff = differences(intended(circuit, comps), built, pins, check_missing=False)
        for names, refs in diff.unintended:
            report.add(Issue("error", "wrong_connection", f"{' and '.join(names)} are joined but must stay separate "
                             f"({_describe(circuit, refs)})", k, names))
    built = physical(circuit)
    final = power_step(circuit)
    for name, refs in differences(design, built, design.pins()).missing:
        report.add(Issue("error", "missing_connection", f"{_describe(circuit, refs)} should be joined to net {name} "
                         "but nothing connects them", final, [name]))


def check_circuit(circuit: Circuit) -> Report:
    report = Report()
    used = {p.component for p in circuit.used_pins()}
    for cid in circuit.components:
        if cid not in used:
            report.add(Issue("warning", "unused_component", f"the {circuit.label(cid)} is not connected to anything",
                             None, [cid]))
    check_layout(circuit, report)
    view = physical(circuit) if circuit.layout is not None else intended(circuit)
    usage = sketch_usage(circuit)
    at = power_step(circuit)
    report.extend(check_electrical(circuit, view, pin_modes(circuit, view, usage), step=at))
    report.extend(check_firmware(circuit, view, usage, step=at))
    return report


def check_design(circuit: Circuit) -> Report:
    """Electrical and firmware checks on the intended nets only (no layout needed). Used while generating."""
    report = Report()
    view = intended(circuit)
    usage = sketch_usage(circuit)
    used = {p.component for p in circuit.used_pins()}
    for cid in circuit.components:
        if cid not in used:
            report.add(Issue("warning", "unused_component", f"the {circuit.label(cid)} is not connected to anything",
                             None, [cid]))
    report.extend(check_electrical(circuit, view, pin_modes(circuit, view, usage)))
    report.extend(check_firmware(circuit, view, usage))
    return report


__all__ = ["check_circuit", "check_design", "check_layout", "power_step", "pin_modes", "sketch_usage"]
