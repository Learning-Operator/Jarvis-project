"""Fast, model-free verdicts on breadboard steps: what changed, which holes, right or wrong, and the fix.

    checker = FastChecker.for_plan(plan, grid)       # None when the plan has no circuit (not a wiring task)
    outcome = checker.check(frame, step)             # once per settle; a few ms
    outcome.decision        # "done" | "mistake" | "in_progress" | None (cannot explain: ask the model)
    outcome.correction      # {"part", "pin", "seen_at", "should_be", "say", "box", "confidence"}

Expected holes come from the circuit the plan was made from (``plan.meta["circuit"]``, written by
``jarvis_circuit.to_task_instructions``): the step's ``place`` components with their Layout pins, and
its ``wires``. Observed holes come from ``change.ChangeDetector`` blobs, matched to the step's items.

Right or wrong is decided by jarvis_circuit's own net comparison (``jarvis_circuit.compare``), not by
exact holes: a leg in a different hole of the same 5-hole strip, or a part and its wire moved together
to another free strip, is not a mistake. A leg in a different strip than planned *is* a mistake when
``compare`` says the step is not right, or when another step relies on that strip (later instructions
name the planned holes, so a resistor one column off in step 1 would break step 2). The fix names the
planned hole.

The fix is spoken as is (no model call): short templates for one/N holes left/right, across the
centre gap, wrong row (strip vs rail), and flip the LED. "left/right" is as the camera sees the board.

Limits: an LED seen from straight above hides its legs, so its footprint is fitted to the dome's centre
assuming the planned polarity; a reversed LED is only reported when an observation says which leg is
where (``verdict`` with explicit pins, e.g. from a model). Removed parts and changes the step does not
explain are left to the model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .board import BoardGrid, node, split_hole
from .change import Blob, Change, ChangeDetector

MAX_MATCH_PITCH = 6.0      # a blob further than this from every expected item is not explained


@dataclass
class Item:
    """One thing a step adds: a part on the board, or a jumper wire."""
    kind: str                       # "part" | "wire"
    id: str                         # "LED1", "W1"
    ends: Dict[str, str]            # pin name (or "from"/"to") -> hole name, or "U1.D13" for an off-board pin
    type: str = ""                  # library part id ("led", "resistor") or "wire"

    def board_ends(self) -> Dict[str, str]:
        return {k: v for k, v in self.ends.items() if _is_hole(v)}


@dataclass
class FastOutcome:
    decision: Optional[str]                     # done | mistake | in_progress | None
    reason: str = ""                            # why there is no decision, or what was seen
    confidence: float = 0.0
    seen: str = ""
    problem: Optional[str] = None
    correction: Optional[Dict[str, Any]] = None
    observed: Dict[str, Dict[str, str]] = field(default_factory=dict)   # item id -> end -> hole
    change: Optional[Change] = None
    nothing_changed: bool = False
    timings_ms: Dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------- expectation

def step_items(circuit: Any, step: int) -> List[Item]:
    """The parts and wires a circuit step adds, with their planned holes (from the circuit's Layout)."""
    if not circuit.steps or not 1 <= step <= len(circuit.steps):
        return []
    s = circuit.steps[step - 1]
    layout = circuit.layout
    items: List[Item] = []
    if layout is None:
        return items
    for cid in s.place:
        pl = layout.placements.get(cid)
        if pl is not None:
            items.append(Item("part", cid, {pin: str(h) for pin, h in pl.pins.items()}, circuit.components[cid].type))
    for wid in s.wires:
        w = layout.wire(wid)
        if w is not None:
            items.append(Item("wire", wid, {"from": str(w.a), "to": str(w.b)}, "wire"))
    return items


def _is_hole(text: str) -> bool:
    try:
        split_hole(text)
        return True
    except ValueError:
        return False


# ------------------------------------------------------------------ wording

def _short_name(circuit: Any, item: Item) -> str:
    if item.kind == "wire":
        return "wire"
    t = item.type
    if t == "led":
        return "LED"
    if t == "resistor":
        return "resistor"
    return str(circuit.components[item.id].part.name).lower() if circuit is not None else t


def _pin_phrase(circuit: Any, item: Item, pin: str, seen: str) -> str:
    """What to call one leg/end in a short sentence."""
    if item.type == "led":
        return "LED's long leg" if pin == "anode" else "LED's short leg"
    if item.kind == "wire":
        return "wire end"
    return f"{_short_name(circuit, item)} leg"     # the target hole says which one


def _direction(grid: Optional[BoardGrid], seen: str, want: str) -> str:
    """left/right (or up/down) from the camera's point of view."""
    if grid is None:
        return "right" if split_hole(want)[1] > split_hole(seen)[1] else "left"
    (sx, sy), (wx, wy) = grid.hole_px(seen), grid.hole_px(want)
    if abs(wx - sx) >= abs(wy - sy):
        return "right" if wx > sx else "left"
    return "down" if wy > sy else "up"


def _holes(n: int) -> str:
    return "one hole" if n == 1 else f"{n} holes"


def move_text(circuit: Any, item: Item, pin: str, seen: str, want: str, grid: Optional[BoardGrid] = None) -> str:
    """One leg in the wrong strip -> a short sentence (about ten words)."""
    what = _pin_phrase(circuit, item, pin, seen)
    (srow, scol), (wrow, wcol) = split_hole(seen), split_hole(want)
    s_rail, w_rail = len(srow) == 2, len(wrow) == 2
    if s_rail != w_rail or (s_rail and w_rail):
        return f"Wrong row: move the {what} to {want}."
    s_top, w_top = srow in "abcde", wrow in "abcde"
    if s_top != w_top:
        if scol == wcol:
            return f"Move the {what} across the gap, to {want}."
        return f"Move the {what} over the gap, to {want}."
    n = abs(wcol - scol)
    return f"Move the {what} {_holes(n)} {_direction(grid, seen, want)}, to {want}."


def shift_text(circuit: Any, item: Item, seen: Dict[str, str], want: Dict[str, str],
               grid: Optional[BoardGrid] = None) -> Optional[str]:
    """Every leg off by the same number of columns in the same row half -> move the whole part."""
    shifts = set()
    for pin, w in want.items():
        s = seen.get(pin)
        if s is None or not _is_hole(s) or not _is_hole(w):
            return None
        (srow, scol), (wrow, wcol) = split_hole(s), split_hole(w)
        if len(srow) == 2 or len(wrow) == 2 or (srow in "abcde") != (wrow in "abcde"):
            return None
        shifts.add(wcol - scol)
    if len(shifts) != 1 or 0 in shifts or len(want) < 2:
        return None
    n = abs(shifts.pop())
    first = next(iter(want))
    targets = " and ".join(want[p] for p in want)
    return f"Move the {_short_name(circuit, item)} {_holes(n)} {_direction(grid, seen[first], want[first])}, to {targets}."


def flip_text(circuit: Any, item: Item, want: Dict[str, str]) -> str:
    if item.type == "led" and "anode" in want:
        return f"Flip the LED: long leg goes in {want['anode']}."
    first = next(iter(want))
    return f"Turn the {_short_name(circuit, item)} around: {first} goes in {want[first]}."


# ------------------------------------------------------------------ checker

class FastChecker:
    def __init__(self, circuit: Any, grid: BoardGrid, detector: Optional[ChangeDetector] = None,
                 min_confidence: float = 0.6) -> None:
        self.circuit = circuit
        self.grid = grid
        self.detector = detector or ChangeDetector(grid)
        self.min_confidence = min_confidence
        self.known: Dict[str, Dict[str, str]] = {}    # items seen right in earlier steps (id -> ends)

    @classmethod
    def for_plan(cls, plan: Any, grid: BoardGrid, **kw: Any) -> Optional["FastChecker"]:
        """A checker for a plan made by jarvis_circuit, or None (no circuit, or no breadboard layout)."""
        data = (getattr(plan, "meta", None) or {}).get("circuit")
        if not isinstance(data, dict):
            return None
        from jarvis_circuit import circuit_from_dict

        try:
            circuit = circuit_from_dict(data)
        except Exception:
            return None
        if circuit.layout is None or circuit.board is None:
            return None
        if grid.board != circuit.board.id:
            grid = BoardGrid.from_corners(grid.corners, circuit.board.id, grid.image_size, grid.px_per_pitch)
        return cls(circuit, grid, **kw)

    def step_done(self, step: Optional[int] = None, observed: Optional[Dict[str, Dict[str, str]]] = None) -> None:
        """The step is finished: remember where its items really are, and start the next step from here."""
        self.detector.step_done()
        if observed:
            self.known.update(observed)

    # ----------------------------------------------------------- per settle

    def check(self, frame: Any, step: int, clock: Any = time.perf_counter) -> FastOutcome:
        t0 = clock()
        change = self.detector.update(frame, clock)
        t1 = clock()
        out = self._decide(change, step)
        out.change = change
        out.timings_ms = {"change": round((t1 - t0) * 1000, 2), "fastcheck": round((clock() - t1) * 1000, 2)}
        return out

    def _decide(self, change: Change, step: int) -> FastOutcome:
        if change.first:
            return FastOutcome(None, "first look: nothing to compare with yet")
        s = self.circuit.steps[step - 1] if 1 <= step <= len(self.circuit.steps) else None
        items = step_items(self.circuit, step)
        if s is None or s.kind != "build" or not items:
            return FastOutcome(None, "this step has no holes to check")   # upload / test: the model looks
        if not change.changed:
            return FastOutcome(None, "nothing changed since the last look", nothing_changed=True)
        if any(b.kind == "removed" for b in change.blobs):
            return FastOutcome(None, "something was taken away; the model looks")
        added = change.added
        if not added:
            return FastOutcome("in_progress", "nothing of this step is on the board", 0.7,
                               seen="Nothing new on the board yet.")
        matched = self._match(added, items)
        if matched is None:
            return FastOutcome(None, "a change the step does not explain")
        observed: Dict[str, Dict[str, str]] = {}
        confidence = 1.0
        boxes: Dict[str, List[int]] = {}
        for item, blob in matched:
            ends, conf = self._observe(item, blob)
            if ends is None:
                return FastOutcome(None, f"could not read the holes of {item.id}")
            observed[item.id] = ends
            boxes[item.id] = blob.box
            confidence = min(confidence, conf)
        out = self.verdict(step, observed, confidence, boxes)
        return out

    def _match(self, blobs: List[Blob], items: List[Item]) -> Optional[List[Tuple[Item, Blob]]]:
        """Each blob to the nearest unclaimed item of a compatible shape; None if one fits nothing."""
        p = self.grid.px_per_pitch
        free = list(items)
        pairs: List[Tuple[Item, Blob]] = []
        for blob in blobs:
            best, best_d = None, None
            for item in free:
                anchors = [np.asarray(self.grid.rect_xy(h)) for h in item.board_ends().values()]
                if not anchors:
                    continue
                compact = len(anchors) == 2 and np.linalg.norm(anchors[0] - anchors[1]) <= 1.5 * p
                if compact == blob.elongated and item.kind == "part":
                    continue
                if blob.elongated and blob.ends:
                    pts = [np.asarray(e) for e in blob.ends]
                    d = float(np.mean([min(np.linalg.norm(a - q) for q in pts) for a in anchors])) / p
                else:
                    d = float(np.linalg.norm(np.mean(anchors, axis=0) - np.asarray(blob.centre))) / p
                if d <= MAX_MATCH_PITCH and (best_d is None or d < best_d):
                    best, best_d = item, d
            if best is None:
                return None
            free.remove(best)
            pairs.append((best, blob))
        return pairs

    def _observe(self, item: Item, blob: Blob) -> Tuple[Optional[Dict[str, str]], float]:
        """Where the item's ends are, as holes (or the off-board pin), and how sure we are."""
        grid = self.grid
        want = item.ends
        on_board = item.board_ends()
        if not blob.elongated:
            if len(on_board) != 2:
                return None, 0.0
            (p1, h1), (p2, h2) = on_board.items()
            a, b = np.asarray(grid.rect_xy(h1)), np.asarray(grid.rect_xy(h2))
            c = np.asarray(blob.centre)
            s1 = grid.rect_to_hole(*(c - (b - a) / 2), max_dist=0.5)
            s2 = grid.rect_to_hole(*(c + (b - a) / 2), max_dist=0.5)
            if s1 is None or s2 is None:
                return None, 0.0
            return {p1: s1, p2: s2}, 0.75
        legs = [(h, r) for h, r in zip(blob.legs, blob.leg_residual)]
        holes = [h for h, _ in legs if h]
        off = [h for h, _ in legs if not h]
        pins = [k for k, v in want.items() if not _is_hole(v)]
        if len(holes) + len(off) != 2 or len(off) > len(pins) or len(holes) < len(on_board):
            return None, 0.0
        names = list(on_board)
        # pair observed holes with expected ends: whichever pairing is closer in total
        best = None
        for order in ([0, 1], [1, 0]) if len(names) == 2 else ([0], [1]) if len(holes) == 2 else ([0],):
            got = [holes[i] for i in order]
            d = sum(_hole_dist(grid, g, on_board[n]) for g, n in zip(got, names))
            if best is None or d < best[0]:
                best = (d, dict(zip(names, got)))
        ends = dict(best[1])
        for pin in pins:
            ends[pin] = want[pin]           # the off-board end: the camera only sees it leave the board
        worst = max([r for h, r in legs if h] or [0.0])
        conf = 0.9 if worst <= 0.35 else 0.7
        return ends, conf

    # ---------------------------------------------------------------- verdict

    def verdict(self, step: int, observed: Dict[str, Dict[str, str]], confidence: float = 0.9,
                boxes: Optional[Dict[str, List[int]]] = None) -> FastOutcome:
        """Right or wrong for what was seen of this step's items (item id -> end -> hole), decided by
        jarvis_circuit's net comparison. Usable with observations from elsewhere, too (a model)."""
        from jarvis_circuit import compare

        items = {i.id: i for i in step_items(self.circuit, step)}
        result = compare(self.circuit, step, self._observation(step, observed))
        codes = {f.code for f in result.findings}
        seen = "; ".join(f"{iid} in {', '.join(ends.values())}" for iid, ends in observed.items())
        others = self._nodes_used_elsewhere(step)
        if result.status == "correct":
            # Other holes that join the same pins are fine, unless another step relies on the planned
            # strip (its instructions name those holes) or the new strip is one another step will use.
            moved = [(node(ends[pin]), node(hole)) for iid, ends in observed.items() if iid in items
                     for pin, hole in items[iid].board_ends().items()
                     if ends.get(pin) and node(ends[pin]) != node(hole)]
            unseen = [iid for iid in items if iid not in observed]
            if unseen and not moved:
                # a jumper that joins no pins yet (to a rail used later) does not show in the nets
                return FastOutcome("in_progress", "right so far; still to place: " + ", ".join(unseen), confidence,
                                   seen=f"Seen: {seen}.", observed=observed)
            if not unseen and not any(a in others or b in others for a, b in moved):
                same = "" if not result.holes_differ else " (other holes, same connections)"
                return FastOutcome("done", "the step's connections are all made" + same, confidence,
                                   seen=f"Seen: {seen}{same}.", observed=observed)
        # legs in a different strip than planned
        for iid, ends in observed.items():
            item = items.get(iid)
            if item is None:
                continue
            want = item.board_ends()
            wrong = {pin: (ends.get(pin), hole) for pin, hole in want.items()
                     if ends.get(pin) and node(ends[pin]) != node(hole)}
            if result.status == "correct" and len(observed) == len(items):
                # the whole step is seen and joined right: only strips other steps rely on matter
                wrong = {pin: v for pin, v in wrong.items() if node(v[0]) in others or node(v[1]) in others}
            if not wrong:
                continue
            swapped = len(want) == 2 and all(ends.get(a) and node(ends[a]) == node(want[b])
                                             for a, b in zip(want, reversed(list(want))))
            if swapped and ("reversed" in codes or item.type == "led"):
                say, pin = flip_text(self.circuit, item, want), next(iter(want))
            else:
                say = shift_text(self.circuit, item, {p: ends.get(p) for p in want}, want, self.grid)
                pin = next(iter(wrong))
                if say is None:
                    say = move_text(self.circuit, item, pin, wrong[pin][0], wrong[pin][1], self.grid)
            seen_at, should_be = (wrong[pin] if pin in wrong else (ends.get(pin), want[pin]))
            correction = {"part": iid, "pin": pin, "seen_at": seen_at, "should_be": should_be, "say": say,
                          "box": (boxes or {}).get(iid), "confidence": round(confidence, 2)}
            problem = f"{iid} {pin} is in {seen_at}, planned {should_be}"
            return FastOutcome("mistake", "a leg is in a different strip than planned", confidence,
                               seen=f"Seen: {seen}.", problem=problem, correction=correction, observed=observed)
        if result.status == "in_progress":
            return FastOutcome("in_progress", "right so far; the rest of the step is still to do", confidence,
                               seen=f"Seen: {seen}.", observed=observed)
        return FastOutcome(None, "the circuit check found a problem the holes do not explain: " + result.to_text(),
                           observed=observed)

    def _nodes_used_elsewhere(self, step: int) -> set:
        """Strips and rails that items of other steps are planned in (rails are shared by design)."""
        used = set()
        for k in range(1, len(self.circuit.steps) + 1):
            if k == step:
                continue
            for item in step_items(self.circuit, k):
                used.update(node(h) for h in item.board_ends().values())
        return {n for n in used if not n.startswith("rail:")}

    def _observation(self, step: int, observed: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
        """compare()'s input: earlier steps as planned (or as seen), this step as seen."""
        placements: Dict[str, Dict[str, str]] = {}
        wires: List[Dict[str, str]] = []
        for k in range(1, step + 1):
            for item in step_items(self.circuit, k):
                ends = observed.get(item.id) if k == step else self.known.get(item.id, item.ends)
                if ends is None:
                    continue                # this step's items not seen yet
                if item.kind == "part":
                    placements[item.id] = dict(ends)
                else:
                    wires.append({"id": item.id, "from": ends["from"], "to": ends["to"]})
        return {"placements": placements, "wires": wires}


def _hole_dist(grid: BoardGrid, a: str, b: str) -> float:
    (ax, ay), (bx, by) = grid.rect_xy(a), grid.rect_xy(b)
    return float(np.hypot(ax - bx, ay - by))


__all__ = ["FastChecker", "FastOutcome", "Item", "step_items", "move_text", "shift_text", "flip_text"]
