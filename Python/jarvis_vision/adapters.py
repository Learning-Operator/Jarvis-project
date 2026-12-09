"""One object per kind of task. Everything the core must not know lives behind this.

An Adapter supplies, for its domain:
  * a hint added to the recognition prompt (what the parts look like, how to name them)
  * which recognized parts it can reason about (``usable``)
  * the rules and reply format for asking a model to design something (``rules``, ``fmt``)
  * how to turn one part of a model's design into an Entity (``entity_from_design``)
  * a deterministic checker that decides whether a design really works (``check``)
  * which viewer the frontend should use (``viewer``)

The model proposes; ``check`` decides. A new domain is one more Adapter in REGISTRY plus a
viewer, with no change to the verifier, the designer loop, the API or the walkthrough.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence

from . import breadboard, general, solid
from .designcheck import DesignReport, check_design
from .geometry import box_of
from .models import Entity
from .inventory import need_from_build
from .perception import InventoryItem, normalize_name

LEGO_RULES = """\
Coordinates:
- x and y are in studs and give the part's lowest corner. layer is the height of the part's
  underside in plate units: 0 means resting on the table, a brick is 3 plates tall, a plate or
  tile is 1 tall. So a brick on the table has layer 0 and a brick on top of it has layer 3.
- rotation 0 means the long side runs along x. rotation 90 means it runs along y.
- A 2x4 brick at x=0, y=0, rotation 0 covers x 0..4 and y 0..2.
Rules a design must follow:
- Use ONLY the parts below, and never more of a part than its count.
- Every part must be attached to the part under it (or above it): footprints must overlap
  on the stud grid. Nothing may float. Two parts must never occupy the same space.
- Nothing can sit on a tile.
- Order the steps so each step attaches to what is already built.
- Aim for a small, recognizable design. Use fewer than 6 parts or 3 steps when the inventory is small."""

LEGO_FORMAT = """\
Reply with JSON only:
{"designs": [{"name": "...", "description": "one sentence",
  "steps": [{"instruction": "plain sentence", "adds": [
     {"kind": "brick_2x4", "color": "red", "x": 0, "y": 0, "layer": 0, "rotation": 0}]}]}]}"""

BOARD_RULES = """\
The board is a solderless breadboard with columns 1 to 30 and rows 0 to 9. In one column,
rows 0-4 are connected to each other and rows 5-9 are connected to each other; the two halves
are NOT connected. A hole is (col, row).
- resistor: legs at (col, row) and (col + span, row). span is 3 unless you set it.
- led: legs at (col, row) and (col + 1, row). The anode (long leg) is the left leg unless you
  set "anode": "right".
- wire: from (col, row) to (to_col, to_row).
- battery: plus lead at (col, row), minus lead at (to_col, to_row).
Rules a design must follow:
- Use ONLY the parts below, never more than their counts, and keep every leg on the board.
- Two legs may not share a hole (a wire end may share with one other leg).
- Every LED needs a resistor in series with it, and the circuit must form a closed loop from
  the battery's plus through the resistor and LED (anode to cathode) to the battery's minus.
- The battery's two sides must not be joined by wire alone.
- Order the steps so the circuit is built one component at a time. 3 to 6 steps."""

BOARD_FORMAT = """\
Reply with JSON only:
{"designs": [{"name": "...", "description": "one sentence",
  "steps": [{"instruction": "plain sentence", "adds": [
     {"kind": "resistor", "value": "220ohm", "col": 5, "row": 2},
     {"kind": "led", "color": "red", "col": 8, "row": 2, "anode": "left"},
     {"kind": "wire", "col": 8, "row": 6, "to_col": 12, "to_row": 7},
     {"kind": "battery", "col": 1, "row": 0, "to_col": 2, "to_row": 0}]}]}]}"""

GENERAL_RULES = """\
You are given a list of tools and parts that someone has on their table. Propose useful things they can
make or do with them.
Rules a project must follow:
- Use the parts below by their exact kind names, and never more of a part than its count.
- Every necessary tool, material, and consumable must be on the list. Include its count and any
  listed color, size, and material in the structured parts. Do not invent variants.
- Count an item when first introduced; refer to it in the instructions when reusing that same item.
- It must be something one person can really do in under an hour with what is listed. Do not propose
  anything dangerous: no weapons, no fire or heat beyond a normal kitchen, no mains electricity.
- If a step uses a sharp or hot tool, say so in the step's tip.
- Use up to 10 steps. Each step describes one action and lists the parts it introduces.
  Say what the finished thing is and what it is for in the description."""

GENERAL_FORMAT = """\
Reply with JSON only:
{"designs": [{"name": "...", "description": "what it is and what it is for",
  "steps": [{"instruction": "plain sentence", "tip": "optional short tip or safety note", "parts": [
     {"kind": "phillips_screwdriver", "count": 1}]}]}]}"""


def _lego_entity(p: Dict[str, Any]) -> Entity:
    return Entity(kind=normalize_name(p["kind"]),
                  location=(int(p["x"]), int(p["y"]), int(p["layer"])),
                  attributes={"color": normalize_name(p["color"])} if p.get("color") else {},
                  orientation=int(p.get("rotation", 0)) % 360)


def _board_entity(p: Dict[str, Any]) -> Entity:
    attrs: Dict[str, Any] = {}
    for key in ("color", "value", "anode"):
        if p.get(key):
            attrs[key] = normalize_name(p[key]) if key != "anode" else str(p[key]).lower()
    for key in ("span", "to_col", "to_row"):
        if p.get(key) is not None:
            attrs[key] = int(p[key])
    return Entity(kind=normalize_name(p["kind"]), location=(int(p["col"]), int(p["row"])),
                  attributes=attrs, orientation=None)


def _lego_usable(item: InventoryItem) -> bool:
    return box_of(Entity(kind=item.kind, location=(0, 0, 0), attributes={}, orientation=0)) is not None


def _board_usable(item: InventoryItem) -> bool:
    return item.kind in ("resistor", "led", "wire", "battery")


def _any_usable(item: InventoryItem) -> bool:
    return True


@dataclass(frozen=True)
class Adapter:
    domain: str
    title: str                       # "LEGO builds", used in prompts
    hint: str                        # added to the recognition prompt
    rules: str
    fmt: str
    viewer: str                      # frontend viewer id: "bricks" | "board"
    usable: Callable[[InventoryItem], bool]
    entity_from_design: Callable[[Dict[str, Any]], Entity]
    check: Callable[[Any, Optional[Sequence[InventoryItem]]], DesignReport]
    need: Callable[..., Sequence[InventoryItem]]     # need(build, through_step=None): parts to gather
    parts_key: str = "adds"           # which key of a design step lists its parts
    finish: Optional[Callable[[Any, Sequence[InventoryItem]], None]] = None     # fill in a built design from the parts list
    parts_text: Optional[Callable[[InventoryItem], str]] = None                # how to list a part in the prompt

    def usable_items(self, inventory: Sequence[InventoryItem]):
        return [i for i in inventory if self.usable(i)]


LEGO = Adapter(
    domain="lego", title="LEGO builds",
    hint=("The parts are LEGO elements. For bricks, plates, tiles and similar studded parts put the stud "
          "dimensions IN the kind, smaller number first: brick_2x4, plate_1x8, tile_2x2. "
          "Count intact assembled modules as modules, not guessed hidden individual bricks. "
          "Describe distinguishing visible landmarks in attributes.description. Count studs only "
          "when clearly visible; otherwise use a descriptive unknown-size kind. Exclude tables, "
          "instruction booklets, printed model illustrations, packaging and other background objects; "
          "they are not LEGO inventory."),
    rules=LEGO_RULES, fmt=LEGO_FORMAT, viewer="bricks",
    usable=_lego_usable, entity_from_design=_lego_entity, check=check_design, need=need_from_build)

BOARD = Adapter(
    domain="breadboard", title="breadboard circuits",
    hint=("The parts are electronic components. Use these kind names: resistor, led, wire, battery, and "
          "put a value (220ohm) or color in attributes when visible."),
    rules=BOARD_RULES, fmt=BOARD_FORMAT, viewer="board",
    usable=_board_usable, entity_from_design=_board_entity, check=breadboard.check_board, need=breadboard.need_of)

ANYTHING = Adapter(
    domain="anything", title="projects",
    hint=("The objects can be any tools, parts, materials or household items. Name each one with the most specific "
          "common name you are confident of, for example phillips_screwdriver, wood_screw, claw_hammer, "
          "jumper_wire, 9v_battery, never just 'tool' or 'part'. Put size, material or color in attributes. "
          "Count every individual object separately. If you cannot tell what something is, give your best guess "
          "with a LOW confidence instead of inventing a confident name, and never list anything you cannot see."),
    rules=GENERAL_RULES, fmt=GENERAL_FORMAT, viewer="parts",
    usable=_any_usable, entity_from_design=general.entity_from_design, check=general.check_project,
    need=general.need_of, parts_key="parts")

SOLIDS_RULES = """\
Parts are simple 3D solids with sizes in centimetres. Place each one by giving:
- x, y: where the lowest corner of the part's bounding box is, in cm, on the table (x to the right, y away from you).
- z: the height of the part's underside above the table in cm. z = 0 means resting on the table.
- axis: which direction the part's long side runs: "x" or "y" (lying down) or "z" (standing up).
Use the sizes listed for each axis below to work out where the part ends.
Rules a design must follow:
- Use ONLY the parts below, never more than their counts.
- Parts can only rest on the table or on top of other parts. No glue, tape, screws or bending, and no leaning.
- Two parts must never occupy the same space. Parts may touch.
- Every part must be directly on the table or directly on top of another part, with its centre of
  gravity over what holds it up, or it will topple.
- Balls and lying cylinders roll, so prefer to keep them out unless something stops them.
- Order the steps so each part has something under it when it is placed. Use up to 10 steps.
- Make something recognizable (a tower, bridge, shelf, stand, bridge, gate...) and say what it is in the description."""

SOLIDS_FORMAT = """\
Reply with JSON only:
{"designs": [{"name": "...", "description": "what it is",
  "steps": [{"instruction": "plain sentence", "adds": [
     {"kind": "pencil", "x": 0, "y": 0, "z": 0, "axis": "x"}]}]}]}"""

OBJECTS3D = Adapter(
    domain="objects3d", title="3D stacking builds",
    hint=ANYTHING.hint, rules=SOLIDS_RULES, fmt=SOLIDS_FORMAT, viewer="solids",
    usable=solid.usable, entity_from_design=solid.entity_from_design, check=solid.check_solids,
    need=solid.need_of, finish=solid.finish, parts_text=solid.parts_text)

REGISTRY: Dict[str, Adapter] = {"lego": LEGO, "breadboard": BOARD, "anything": ANYTHING, "objects3d": OBJECTS3D}


def get_adapter(domain: Optional[str]) -> Adapter:
    """Unknown or missing domains fall back to LEGO, the original behaviour."""
    return REGISTRY.get(domain or "lego", LEGO)


def known_domains():
    return sorted(REGISTRY)
