"""Step checks where the model only finds the parts and code decides whether they are in the right place.

    judge = LayoutJudge()                        # local Qwen-VL through Ollama by default
    verdict = judge.judge(frame, plan, step)     # same answer shape as plan.GeminiStepJudge

Why: asked "is this step done?" with the expected result in the prompt, small vision models (measured:
qwen2.5vl:7b, qwen3-vl:8b) answer "done" for a block put a hand's width from where it belongs: the text
wins over the picture. Asked only where the named parts are, with nothing about where they should be,
the same model gives boxes close enough to tell touching from a gap. So:

  1. once per step, the step's expected result becomes a few checks between named parts
     (``layout_checks``: from ``plan.meta["layout_checks"]`` if the plan carries them, else asked of the
     model as text and cached);
  2. every look, one neutral image question: where is each part (box as fractions of the image);
  3. the checks are decided in code from the boxes, and a failed one gives a short spoken fix:
     "Slide the red block left until it touches the blue block."

Checks (``a`` and ``b`` are part names as the plan writes them):

    {"kind": "present", "a": ...}
    {"kind": "touching", "a": ..., "b": ..., "side": "left|right|above|below"}   a touches b on b's side
    {"kind": "side", "a": ..., "b": ..., "side": "left|right|above|below"}       a is on that side of b
    {"kind": "corner", "a": ..., "corner": "top-left|top-right|bottom-left|bottom-right", "b": container or null}
    {"kind": "inside", "a": ..., "b": ...}

Sides are as the camera sees them. A part of this step that is not visible yet means "in progress"; a
part of an earlier step that is missing is a mistake. A step whose expected result has no checkable
layout (folding, tightening) falls back to ``fallback`` (the usual judge), if given.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .plan import encode_frame

SIDES = ("left", "right", "above", "below")
CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
KINDS = ("present", "touching", "side", "corner", "inside")


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float: return max(1e-6, self.x1 - self.x0)
    @property
    def h(self) -> float: return max(1e-6, self.y1 - self.y0)
    @property
    def cx(self) -> float: return (self.x0 + self.x1) / 2
    @property
    def cy(self) -> float: return (self.y0 + self.y1) / 2


# ------------------------------------------------------------------ prompts

def locate_prompt(names: Sequence[str]) -> str:
    return ("Find these objects in the photo: " + ", ".join(names) + ". For each, say whether it is visible and give "
            "its bounding box as fractions of the image width and height (x0 = left edge, y0 = top edge, x1 = right "
            "edge, y1 = bottom edge, all 0 to 1). Only report what you can see.\n"
            'Reply JSON: {"objects": [{"name": "...", "visible": true|false, "x0": 0.0, "y0": 0.0, "x1": 0.0, "y1": 0.0}]}')


def checks_prompt(plan: Any, step: int) -> str:
    this = next(s for s in plan.steps if s.index == step)
    parts = parts_through(plan, step)
    return "\n".join([
        "Turn the expected result of one step of a hands-on task into layout checks a camera looking down can test.",
        f"Step: {this.instruction}",
        f"Expected result: {this.expected_result}",
        "Parts that may be visible: " + ", ".join(parts),
        "Use only these check kinds (a and b are part names from the list; sides are as seen in the image):",
        '  {"kind": "present", "a": part}',
        '  {"kind": "touching", "a": part, "b": part, "side": "left|right|above|below"}  (a touches b, on that side of b)',
        '  {"kind": "side", "a": part, "b": part, "side": "left|right|above|below"}  (a is on that side of b)',
        '  {"kind": "corner", "a": part, "corner": "top-left|top-right|bottom-left|bottom-right", "b": part or null}  (a in that corner of b, or of the image)',
        '  {"kind": "inside", "a": part, "b": part}',
        "Only what the expected result states. If it says nothing about where parts are (a fold, a tightened screw), reply with no checks.",
        'Reply JSON: {"checks": [...]}',
    ])


def parts_through(plan: Any, step: int) -> List[str]:
    seen: List[str] = []
    for s in plan.steps:
        if s.index <= step:
            for m in s.materials_used or []:
                if m not in seen:
                    seen.append(m)
    for m in getattr(plan, "materials", []) or []:      # containers (a mat, a board) the checks may name
        name = getattr(m, "name", None)
        if name and name not in seen and getattr(m, "kind", "") == "tool":
            seen.append(name)
    return seen


# ------------------------------------------------------------------ parsing

def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def parse_boxes(text: str) -> Dict[str, Optional[Box]]:
    """{normalized name: Box or None (not visible)}. Raises ValueError if the reply is not usable JSON."""
    data = json.loads(text)
    objs = data.get("objects") if isinstance(data, dict) else None
    if not isinstance(objs, list):
        raise ValueError("no objects list in the model's reply")
    out: Dict[str, Optional[Box]] = {}
    for o in objs:
        if not isinstance(o, dict) or not o.get("name"):
            continue
        key = _norm(o["name"])
        try:
            vals = [float(o[k]) for k in ("x0", "y0", "x1", "y1")]
        except (KeyError, TypeError, ValueError):
            vals = []
        if not o.get("visible", True) or len(vals) != 4:
            out.setdefault(key, None)
            continue
        if max(vals) > 1.5:                 # pixels on a 0..1000 grid (Qwen's habit) or similar
            vals = [v / 1000.0 for v in vals]
        x0, x1 = sorted((vals[0], vals[2]))
        y0, y1 = sorted((vals[1], vals[3]))
        out[key] = Box(x0, y0, x1, y1)
    return out


def parse_checks(text: str, names: Sequence[str]) -> List[Dict[str, Any]]:
    data = json.loads(text)
    raw = data.get("checks") if isinstance(data, dict) else data
    known = {_norm(n): n for n in names}
    out = []
    for c in raw if isinstance(raw, list) else []:
        if not isinstance(c, dict) or c.get("kind") not in KINDS:
            continue
        a, b = known.get(_norm(c.get("a") or "")), known.get(_norm(c.get("b") or ""))
        if a is None or (c["kind"] in ("touching", "side", "inside") and b is None):
            continue
        if c["kind"] in ("touching", "side") and c.get("side") not in SIDES:
            continue
        if c["kind"] == "corner" and c.get("corner") not in CORNERS:
            continue
        out.append({**c, "a": a, "b": b})
    return out


# ------------------------------------------------------------------ geometry

def _find(boxes: Dict[str, Optional[Box]], name: str) -> Tuple[bool, Optional[Box]]:
    """(reported, box). Matches exact names first, then one containing the other ("red block" ~ "red 2x4 block")."""
    key = _norm(name)
    if key in boxes:
        return True, boxes[key]
    for k, v in boxes.items():
        if key in k or k in key:
            return True, v
    return False, None


def _gap(a: Box, b: Box, side: str) -> float:
    """How far a is from touching b on b's ``side`` (negative: overlapping), in image fractions."""
    return {"right": a.x0 - b.x1, "left": b.x0 - a.x1, "below": a.y0 - b.y1, "above": b.y0 - a.y1}[side]


def _on_side(a: Box, b: Box, side: str) -> bool:
    return {"right": a.cx > b.cx, "left": a.cx < b.cx, "below": a.cy > b.cy, "above": a.cy < b.cy}[side]


def _toward(side: str) -> str:
    """The way to move a part that is too far out on ``side``."""
    return {"right": "left", "left": "right", "below": "up", "above": "down"}[side]


def evaluate(check: Dict[str, Any], boxes: Dict[str, Optional[Box]], touch_tolerance: float = 0.25
             ) -> Tuple[str, Optional[str], Optional[str]]:
    """("ok" | "missing" | "wrong", problem, fix) for one check."""
    a_name, b_name = check["a"], check.get("b")
    _, a = _find(boxes, a_name)
    if a is None:
        return "missing", f"I can't see the {a_name}.", None
    if check["kind"] == "present":
        return "ok", None, None
    b = None
    if b_name:
        _, b = _find(boxes, b_name)
        if b is None:
            return "missing", f"I can't see the {b_name}.", None
    kind = check["kind"]
    if kind in ("touching", "side"):
        side = check["side"]
        where = {"right": "right of", "left": "left of", "above": "above", "below": "below"}[side]
        if not _on_side(a, b, side):
            return ("wrong", f"The {a_name} is not {where} the {b_name}.",
                    f"Move the {a_name} so it is {where} the {b_name}.")
        if kind == "touching":
            size = min(a.w, b.w) if side in ("left", "right") else min(a.h, b.h)
            gap = _gap(a, b, side)
            if gap > touch_tolerance * size:
                about = "about half its width" if side in ("left", "right") and gap < 0.75 * a.w else None
                move = _toward(side)
                verb = "Slide" if side in ("left", "right") else "Push"
                fix = f"{verb} the {a_name} {move} until it touches the {b_name}."
                problem = f"There is a gap between the {a_name} and the {b_name}" + (f", {about}." if about else ".")
                return "wrong", problem, fix
            overlap = (min(a.y1, b.y1) - max(a.y0, b.y0)) if side in ("left", "right") else (min(a.x1, b.x1) - max(a.x0, b.x0))
            if overlap < 0.25 * (min(a.h, b.h) if side in ("left", "right") else min(a.w, b.w)):
                along = "up or down" if side in ("left", "right") else "left or right"
                return ("wrong", f"The {a_name} is beside the {b_name} but not lined up with it.",
                        f"Move the {a_name} {along} so it sits flush against the {b_name}.")
        return "ok", None, None
    if kind == "inside":
        if a.cx < b.x0 or a.cx > b.x1 or a.cy < b.y0 or a.cy > b.y1:
            return "wrong", f"The {a_name} is not on the {b_name}.", f"Put the {a_name} on the {b_name}."
        return "ok", None, None
    if kind == "corner":
        frame = b or Box(0.0, 0.0, 1.0, 1.0)
        corner = check["corner"]
        fx = (a.cx - frame.x0) / frame.w
        fy = (a.cy - frame.y0) / frame.h
        ok_x = fx < 0.4 if "left" in corner else fx > 0.6
        ok_y = fy < 0.4 if "top" in corner else fy > 0.6
        if not (ok_x and ok_y):
            within = f" of the {b_name}" if b_name else ""
            return ("wrong", f"The {a_name} is not in the {corner.replace('-', ' ')} corner{within}.",
                    f"Move the {a_name} into the {corner.replace('-', ' ')} corner{within}.")
        return "ok", None, None
    return "ok", None, None


# ------------------------------------------------------------------ the judge

class LayoutJudge:
    """``client``: anything with ``ask_about_image`` and ``complete`` (default: local Qwen through Ollama).
    ``fallback``: the judge for steps without checkable layout (default: none, answers "unclear")."""

    def __init__(self, client: Any = None, fallback: Any = None, touch_tolerance: float = 0.25) -> None:
        if client is None:
            from .ollama import OllamaClient
            client = OllamaClient(num_predict=400)
        self.client = client
        self.fallback = fallback
        self.touch_tolerance = touch_tolerance
        self.name = f"layout:{getattr(client, 'model', 'model')}"
        self.use_crop = False
        self.last_usage: Dict[str, int] = {}
        self.last_boxes: Dict[str, Optional[Box]] = {}
        self._checks: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}

    def checks_for(self, plan: Any, step: int) -> List[Dict[str, Any]]:
        key = (id(plan), step)
        if key not in self._checks:
            names = parts_through(plan, step)
            given = ((getattr(plan, "meta", None) or {}).get("layout_checks") or {}).get(str(step))
            if given is not None:
                checks = parse_checks(json.dumps({"checks": given}), names)
            else:
                try:
                    checks = parse_checks(self.client.complete(checks_prompt(plan, step), 0.0), names)
                except (ValueError, RuntimeError):
                    checks = []
            self._checks[key] = checks
        return self._checks[key]

    def prepare(self, plan: Any) -> None:
        """Work out every step's checks ahead (one text call each), so no look waits for them."""
        for s in plan.steps:
            self.checks_for(plan, s.index)

    def judge(self, frame: Any, plan: Any, step: int) -> Dict[str, Any]:
        """Always the whole frame (no ``crop``): positions are only meaningful in the full view."""
        checks = self.checks_for(plan, step)
        if not checks:
            if self.fallback is not None:
                return self.fallback.judge(frame, plan, step)
            return {"state": "unclear", "confidence": 0.0, "seen": "This step has no layout I can check.",
                    "problem": None, "fix": None}
        names = parts_through(plan, step)
        image, mime = encode_frame(frame)
        boxes = parse_boxes(self.client.ask_about_image(image, mime, locate_prompt(names)))
        self.last_usage = dict(getattr(self.client, "last_usage", None) or {})
        self.last_boxes = boxes
        this = next(s for s in plan.steps if s.index == step)
        new_parts = {_norm(m) for m in this.materials_used or []}
        seen = ", ".join(n for n in names if _find(boxes, n)[1] is not None) or "none of the parts"
        waiting = False
        for c in checks:
            result, problem, fix = evaluate(c, boxes, self.touch_tolerance)
            if result == "missing":
                missing = c["a"] if _find(boxes, c["a"])[1] is None else c["b"]
                if _norm(missing) in new_parts:
                    waiting = True          # this step's part is not down yet
                    continue
                return {"state": "mistake", "confidence": 0.7, "seen": f"I see: {seen}.", "problem": problem,
                        "fix": f"Put the {missing} back."}
            if result == "wrong":
                return {"state": "mistake", "confidence": 0.85, "seen": f"I see: {seen}.", "problem": problem, "fix": fix}
        if waiting:
            return {"state": "in_progress", "confidence": 0.8, "seen": f"I see: {seen}.", "problem": None, "fix": None}
        return {"state": "done", "confidence": 0.85, "seen": f"I see: {seen}.", "problem": None, "fix": None}


__all__ = ["LayoutJudge", "Box", "evaluate", "parse_boxes", "parse_checks", "checks_prompt", "locate_prompt",
           "parts_through"]
