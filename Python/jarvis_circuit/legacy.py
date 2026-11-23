"""Read the older breadboard build specs (jarvis_vision, domain "breadboard") as circuits.

Those builds give each part's first hole as (column, row 0-9) and no nets; the nets are whatever
the holes join, so they are derived from the layout here. jarvis_vision.breadboard keeps working
as before; this lets the same files use the full checks, step states and the live loop.
"""
from __future__ import annotations

from typing import Any, Dict, List

from .connectivity import physical
from .library import ROWS
from .model import Circuit, Net, Step


def _hole(col: int, row: int) -> str:
    return f"{ROWS[row]}{col}"


def from_breadboard_build(build: Any) -> Circuit:
    from jarvis_vision.breadboard import pins as legacy_pins

    counters: Dict[str, int] = {}
    components: List[Dict[str, Any]] = []
    placements: List[Dict[str, Any]] = []
    wires: List[Dict[str, Any]] = []
    steps: List[Dict[str, Any]] = []

    def new_id(prefix: str) -> str:
        counters[prefix] = counters.get(prefix, 0) + 1
        return f"{prefix}{counters[prefix]}"

    for s in build.steps:
        place: List[str] = []
        step_wires: List[str] = []
        for e in s.adds:
            holes = legacy_pins(e)
            if holes is None:
                raise ValueError(f"step {s.index}: cannot read the {e.kind} at {e.location}")
            a, b = (_hole(*holes[0]), _hole(*holes[1]))
            if e.kind == "resistor":
                cid = new_id("R")
                components.append({"id": cid, "type": "resistor",
                                   "params": {"resistance": str(e.attributes.get("value", "220")).replace("ohm", "")}})
                placements.append({"component": cid, "pins": {"1": a, "2": b}})
                place.append(cid)
            elif e.kind == "led":
                cid = new_id("LED")
                components.append({"id": cid, "type": "led", "params": {"color": e.attributes.get("color", "red")}})
                placements.append({"component": cid, "pins": {"anode": a, "cathode": b}})
                place.append(cid)
            elif e.kind == "wire":
                wid = f"W{len(wires) + 1}"
                wires.append({"id": wid, "from": a, "to": b, "color": e.attributes.get("color", "")})
                step_wires.append(wid)
            elif e.kind == "battery":
                cid = new_id("BAT")
                components.append({"id": cid, "type": "dc_supply",
                                   "params": {"voltage": str(e.attributes.get("voltage", "5"))}})
                for pin, hole, color in (("plus", a, "red"), ("minus", b, "black")):
                    wid = f"W{len(wires) + 1}"
                    wires.append({"id": wid, "from": f"{cid}.{pin}", "to": hole, "color": color})
                    step_wires.append(wid)
                place.append(cid)
        steps.append({"title": f"Step {s.index}", "instruction": s.instruction or f"Step {s.index}",
                      "kind": "power" if any(c.startswith("BAT") for c in place) else "build",
                      "place": place, "wires": step_wires})
    if len(components) < 1:
        raise ValueError("the build has no parts")
    first = components[0]["id"]
    data = {"id": build.build_id, "name": build.name, "board": "breadboard_half", "components": components,
            "nets": [{"name": "placeholder", "pins": [f"{first}.{p}" for p in ("1", "2")]
                      if components[0]["type"] == "resistor" else [f"{first}.anode", f"{first}.cathode"]
                      if components[0]["type"] == "led" else [f"{first}.plus", f"{first}.minus"]}],
            "layout": {"placements": placements, "wires": wires}, "steps": steps,
            "assumptions": ["Converted from a breadboard build spec: the nets are what its holes join."]}
    circuit = Circuit.from_dict(data)
    built = physical(circuit)
    circuit.nets = [Net(net.name if net.names and net.names != ["placeholder"] else f"N{i + 1}", list(net.pins))
                    for i, net in enumerate(n for n in built.nets if len({p.component for p in n.pins}) > 1)]
    return circuit


__all__ = ["from_breadboard_build"]
