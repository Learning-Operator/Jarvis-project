"""The circuit after each step: what is on the board, which wires are in, which connections exist,
what is still to be connected, and what comes next.

    states = step_states(circuit)        # one CircuitState per step
    states[1].to_prompt_text()           # the reference the live loop's judge and advisor read
    circuit_view(circuit, report)        # JSON the web page draws the breadboard from
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .check import check_circuit, power_step
from .connectivity import differences, intended, physical, present
from .layout import wire_text
from .library import BoardDef
from .model import Circuit, PinRef
from .report import Issue, Report


@dataclass
class CircuitState:
    step: int
    total: int
    title: str
    kind: str
    instruction: str
    parts: List[Dict[str, Any]] = field(default_factory=list)       # on the board / connected, with holes
    wires: List[Dict[str, Any]] = field(default_factory=list)
    connections: List[Dict[str, Any]] = field(default_factory=list)  # physical nets with 2+ parts
    pending: List[str] = field(default_factory=list)                 # connections later steps make
    next_step: str = ""
    issues: List[Issue] = field(default_factory=list)
    board: Optional[str] = None
    board_columns: int = 0
    rails: bool = False
    behaviour: str = ""
    firmware_pins: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"step": self.step, "total": self.total, "title": self.title, "kind": self.kind,
                "parts": self.parts, "wires": self.wires, "connections": self.connections, "pending": self.pending,
                "next_step": self.next_step, "issues": [i.to_dict() for i in self.issues]}

    def to_prompt_text(self) -> str:
        lines = [f"Reference circuit after step {self.step} of {self.total} ({self.kind} step)."]
        if self.board:
            lines.append(f"Board: {self.board}, columns 1-{self.board_columns}, rows a-j. In each column, rows a-e "
                         "are joined and rows f-j are joined (the centre gap separates them)" +
                         ("; the + and - rails run the length of the top and bottom edges." if self.rails else "."))
        new = [p for p in self.parts if p["new"]]
        lines.append(f"Parts in place ({len(self.parts)}):")
        for p in self.parts:
            tag = "NEW " if p["new"] else ""
            where = ", ".join(f"{k} in {v}" for k, v in p["legs"].items()) if p["legs"] else "off the board"
            lines.append(f"- {tag}{p['label']}: {where}")
        if self.wires:
            lines.append(f"Jumper wires ({len(self.wires)}):")
            for w in self.wires:
                lines.append(f"- {'NEW ' if w['new'] else ''}{w['text']}")
        if self.connections:
            lines.append("Connections that must exist now (what matters is which legs share a column strip or rail, "
                         "not the exact hole):")
            for c in self.connections:
                where = f" via {', '.join(c['where'])}" if c["where"] else ""
                lines.append(f"- {c['name']}: {'; '.join(c['members'])}{where}")
        if self.pending:
            lines.append("Not connected yet (later steps): " + "; ".join(self.pending))
        if self.kind in ("power", "upload", "test") and self.firmware_pins:
            lines.append("Sketch pin use: " + ", ".join(f"{k} {v}" for k, v in sorted(self.firmware_pins.items())))
        if self.kind == "test" and self.behaviour:
            lines.append(f"Working circuit: {self.behaviour}")
        if not new and self.kind == "build" and not any(w["new"] for w in self.wires):
            lines.append("Nothing new is placed in this step.")
        if self.issues:
            lines.append("Known problems in the plan at this step: " + "; ".join(i.message for i in self.issues))
        if self.next_step:
            lines.append(f"Next step: {self.next_step}")
        return "\n".join(lines)


def _modes_text(circuit: Circuit) -> Dict[str, str]:
    from .check import sketch_usage
    usage = sketch_usage(circuit)
    if usage is None:
        return {}
    return {pin: usage.effective_mode(pin) or "used" for pin in usage.pins()}


def step_state(circuit: Circuit, step: int, report: Optional[Report] = None) -> CircuitState:
    s = circuit.steps[step - 1]
    comps, wires = present(circuit, step)
    prev_comps, prev_wires = present(circuit, step - 1) if step > 1 else (
        {c for c in comps if c not in s.place}, [w for w in wires if w.id not in s.wires])
    prev_ids = {w.id for w in prev_wires}
    layout = circuit.layout
    st = CircuitState(step=step, total=len(circuit.steps), title=s.title, kind=s.kind, instruction=s.instruction,
                      board=circuit.board.name if circuit.board else None,
                      board_columns=circuit.board.columns if circuit.board else 0,
                      rails=bool(circuit.board and circuit.board.rails), behaviour=circuit.behaviour,
                      firmware_pins=_modes_text(circuit))
    used = {p.component for p in circuit.used_pins()}
    for cid in circuit.components:
        if cid not in comps or cid not in used:
            continue
        pl = layout.placements.get(cid) if layout else None
        legs = {}
        if pl:
            for pin, hole in pl.pins.items():
                legs[circuit.describe_pin(PinRef(cid, pin)).split(") ", 1)[-1]] = str(hole)
        st.parts.append({"id": cid, "label": circuit.label(cid), "legs": legs, "new": cid not in prev_comps})
    for w in wires:
        st.wires.append({"id": w.id, "text": wire_text(circuit, w), "color": w.color, "new": w.id not in prev_ids})

    built = physical(circuit, step)
    for net in built.nets:
        if len({p.component for p in net.pins}) < 2:
            continue
        members = [circuit.describe_pin(p) for p in net.pins if p in set(circuit.used_pins())]
        if len(members) < 2:
            continue
        where = [BoardDef.describe_node(n) for n in net.nodes]
        st.connections.append({"name": net.name, "members": members, "where": where})

    final = intended(circuit)
    missing = differences(final, built, {p for p in final.pins()}).missing
    for name, refs in missing:
        shown = [circuit.describe_pin(r) for r in refs if r.component in comps] or \
                [circuit.describe_pin(r) for r in refs]
        st.pending.append(f"{', '.join(shown)} to net {name}")
    if step < len(circuit.steps):
        st.next_step = circuit.steps[step].instruction
    if report is not None:
        st.issues = [i for i in report.issues if i.step == step and i.severity == "error"]
    return st


def step_states(circuit: Circuit, report: Optional[Report] = None) -> List[CircuitState]:
    report = report if report is not None else check_circuit(circuit)
    return [step_state(circuit, s.index, report) for s in circuit.steps]


def describe_step(st: CircuitState) -> str:
    new = [p for p in st.parts if p["new"]]
    bits = [f"the {p['label']} is in {', '.join(p['legs'].values())}" if p["legs"] else f"the {p['label']} is connected"
            for p in new]
    bits += [w["text"] + " is in place" for w in st.wires if w["new"]]
    return ("; ".join(bits).capitalize() + ".") if bits else st.instruction


def circuit_view(circuit: Circuit, report: Optional[Report] = None) -> Dict[str, Any]:
    """Everything the web page needs to draw the board, step by step."""
    report = report if report is not None else check_circuit(circuit)
    step_of_comp: Dict[str, int] = {}
    step_of_wire: Dict[str, int] = {}
    for s in circuit.steps:
        for cid in s.place:
            step_of_comp[cid] = s.index
        for wid in s.wires:
            step_of_wire[wid] = s.index
    parts = []
    for cid, c in circuit.components.items():
        pl = circuit.layout.placements.get(cid) if circuit.layout else None
        color = c.part.visual.get("color", "#888")
        if isinstance(color, str) and color.startswith("param:"):
            color = c.params.get(color.split(":", 1)[1], "#888")
        parts.append({
            "id": cid, "type": c.type, "label": c.label, "category": c.part.category, "mount": c.part.mount,
            "color": color, "step": step_of_comp.get(cid, 0),
            "pins": [{"name": p.name, "role": p.role, "hole": str(pl.pins[p.name]) if pl and p.name in pl.pins else None}
                     for p in c.part.pins if p.role != "nc" or (pl and p.name in pl.pins)],
        })
    wires = []
    for w in (circuit.layout.wires if circuit.layout else []):
        end = lambda e: {"hole": str(e.hole)} if e.hole is not None else {"component": e.pin.component, "pin": e.pin.pin}
        wires.append({"id": w.id, "from": end(w.a), "to": end(w.b), "color": w.color or "yellow",
                      "step": step_of_wire.get(w.id, len(circuit.steps))})
    return {
        "board": circuit.board.to_dict() if circuit.board else None,
        "parts": parts, "wires": wires,
        "nets": [n.to_dict() for n in circuit.nets],
        "steps": [{"index": s.index, "title": s.title, "kind": s.kind} for s in circuit.steps],
        "power_step": power_step(circuit),
        "firmware": circuit.firmware.to_dict() if circuit.firmware else None,
        "behaviour": circuit.behaviour,
        "report": report.to_dict(),
    }


__all__ = ["CircuitState", "step_state", "step_states", "describe_step", "circuit_view"]
