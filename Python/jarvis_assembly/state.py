"""The graph state after each step: what is in place, where, how it is attached, and what comes next.

    states = step_states(assembly)          # one StepState per step, deterministic
    states[2].to_dict()                     # JSON for the page, logs, or a future pose checker
    states[2].to_prompt_text()              # compact text the main model reads as its reference

World frame: millimetres, z up, the ground part centred at the origin on the table (z = 0),
+x is "right", +y is "back" (away from the person), -y is "front".
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .model import Assembly
from .pose import Pose, Vec, q_rotate, v_norm, v_sub
from .solve import Issue, bounds, solve

_DIRS = {(1, 0, 0): "right", (-1, 0, 0): "left", (0, 1, 0): "back", (0, -1, 0): "front",
         (0, 0, 1): "up", (0, 0, -1): "down"}


def direction_word(v: Vec, within_deg: float = 15.0) -> str:
    """The nearest of up/down/left/right/front/back, or the rounded vector if none is close."""
    n = v_norm(v)
    if n < 1e-9:
        return "nowhere"
    best, best_cos = "", -2.0
    for axis, word in _DIRS.items():
        c = sum(a * b for a, b in zip(axis, v)) / n
        if c > best_cos:
            best, best_cos = word, c
    if best_cos >= math.cos(math.radians(within_deg)):
        return best
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, best_cos))))
    if tilt <= 60:          # "up, tilted 20 degrees toward back"
        axis = next(a for a, w in _DIRS.items() if w == best)
        rest = tuple(c / n - best_cos * a for c, a in zip(v, axis))
        lean = direction_word(rest, within_deg=45.0) if v_norm(rest) > 1e-6 else ""
        if lean and not lean.startswith("("):
            return f"{best}, tilted {tilt:.0f} degrees toward {lean}"
    return "(" + ", ".join(f"{c / n:+.2f}" for c in v) + ")"


def relative_words(offset: Vec, min_share: float = 0.3) -> str:
    """'above', 'to the left of and behind', ... for an offset between two centres."""
    n = v_norm(offset)
    if n < 1.0:
        return "at the same place as"
    words = []
    x, y, z = offset
    if abs(z) >= min_share * n:
        words.append("above" if z > 0 else "below")
    if abs(x) >= min_share * n:
        words.append("to the right of" if x > 0 else "to the left of")
    if abs(y) >= min_share * n:
        words.append("behind" if y > 0 else "in front of")
    return " and ".join(words) or "next to"


def facing(pose: Pose) -> Dict[str, str]:
    """Where the part's own axes point in the world: its top (z) and its x side."""
    return {"top": direction_word(q_rotate(pose.q, (0, 0, 1))),
            "x_side": direction_word(q_rotate(pose.q, (1, 0, 0)))}


def _xyz(v: Sequence[float]) -> str:
    return "(" + ", ".join(f"{round(c) + 0:.0f}" for c in v) + ")"


def _r(v: Sequence[float], digits: int = 1) -> List[float]:
    return [round(c, digits) + 0.0 for c in v]


@dataclass
class PartState:
    id: str
    part: str
    label: str
    pose: Pose
    added_in: int
    new: bool
    attached_to: List[Dict[str, str]] = field(default_factory=list)   # [{"part", "joint", "via"}]

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "part": self.part, "label": self.label, **self.pose.to_dict(1),
                "facing": facing(self.pose), "added_in_step": self.added_in, "new": self.new,
                "attached_to": [dict(a) for a in self.attached_to]}


@dataclass
class JointState:
    id: str
    a: str
    b: str
    kind: str
    made_in: int
    new: bool
    hardware: List[Dict[str, Any]]
    a_type: str
    b_type: str

    def to_dict(self) -> Dict[str, Any]:
        out = {"id": self.id, "a": self.a, "b": self.b, "kind": self.kind, "made_in_step": self.made_in,
               "new": self.new, "types": [self.a_type, self.b_type]}
        if self.hardware:
            out["hardware"] = [dict(h) for h in self.hardware]
        return out


@dataclass
class Placement:
    """Where a part added in this step sits relative to the part it attaches to."""
    part: str
    relative_to: str
    joint: str
    offset_mm: Vec            # centre of ``part`` minus centre of ``relative_to``, world axes
    words: str                # "above and to the left of"
    contact_mm: Vec           # where the joint is, world
    facing: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return {"part": self.part, "relative_to": self.relative_to, "joint": self.joint,
                "offset_mm": _r(self.offset_mm), "words": self.words, "contact_mm": _r(self.contact_mm),
                "facing": dict(self.facing)}


@dataclass
class Target:
    """A connector on a part already in place that the next step attaches to."""
    part: str
    connector: str
    type: str
    position_mm: Vec
    normal: str
    for_part: str             # instance id of the part that will attach here

    def to_dict(self) -> Dict[str, Any]:
        return {"part": self.part, "connector": self.connector, "type": self.type,
                "position_mm": _r(self.position_mm), "normal": self.normal, "for_part": self.for_part}


@dataclass
class StepState:
    step: int
    total: int
    title: str
    instruction: str
    expected_result: str
    parts: List[PartState]
    joints: List[JointState]
    placements: List[Placement]
    next_targets: List[Target]
    next_parts: List[str]
    bounds_mm: Optional[Tuple[Vec, Vec]]
    issues: List[Issue]
    assembly_name: str = ""
    next_labels: Dict[str, str] = field(default_factory=dict)   # labels of the next step's parts, by id

    @property
    def new_parts(self) -> List[str]:
        return [p.id for p in self.parts if p.new]

    @property
    def new_joints(self) -> List[str]:
        return [j.id for j in self.joints if j.new]

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "step": self.step, "total": self.total, "title": self.title, "instruction": self.instruction,
            "expected_result": self.expected_result,
            "parts": [p.to_dict() for p in self.parts], "joints": [j.to_dict() for j in self.joints],
            "new_parts": self.new_parts, "new_joints": self.new_joints,
            "placements": [p.to_dict() for p in self.placements],
            "next": {"parts": list(self.next_parts), "targets": [t.to_dict() for t in self.next_targets]},
            "issues": [i.to_dict() for i in self.issues],
        }
        if self.bounds_mm:
            lo, hi = self.bounds_mm
            out["bounds_mm"] = {"min": _r(lo), "max": _r(hi), "size": _r(v_sub(hi, lo))}
        return out

    def to_prompt_text(self, max_parts: int = 25) -> str:
        """The reference the main model reads: short, plain, and only what a camera could check."""
        labels = {p.id: p.label for p in self.parts}
        name = lambda iid: f"{labels.get(iid, iid)} [{iid}]"
        lines = [f"Reference model after step {self.step} of {self.total} (mm, z up, +x right, +y away from the person)."]
        if self.bounds_mm:
            size = v_sub(self.bounds_mm[1], self.bounds_mm[0])
            lines.append(f"Overall size so far: {size[0]:.0f} wide x {size[1]:.0f} deep x {size[2]:.0f} tall.")
        lines.append(f"Parts in place ({len(self.parts)}):")
        shown = sorted(self.parts, key=lambda p: (not p.new, p.added_in))[:max_parts]
        for p in shown:
            f = facing(p.pose)
            tag = "NEW " if p.new else ""
            att = "; ".join(f"joined to {name(a['part'])} ({a['via']})" for a in p.attached_to)
            lines.append(f"- {tag}{name(p.id)} centre {_xyz(p.pose.p)}, top faces {f['top']}, "
                         f"x side faces {f['x_side']}" + (f"; {att}" if att else ""))
        if len(self.parts) > len(shown):
            lines.append(f"- ... and {len(self.parts) - len(shown)} more parts placed in earlier steps")
        for pl in self.placements:
            lines.append(f"In this step {name(pl.part)} goes {pl.words} {name(pl.relative_to)}, "
                         f"top facing {pl.facing['top']}, joined at {_xyz(pl.contact_mm)}.")
        new_j = [j for j in self.joints if j.new]
        for j in new_j:
            hw = ", ".join(f"{h['count']} x {h['name']}" for h in j.hardware)
            lines.append(f"Joint made: {j.a} ({j.a_type}) to {j.b} ({j.b_type})" + (f" with {hw}" if hw else ""))
        if self.next_parts:
            assembly_label = lambda iid: self.next_labels.get(iid, iid)
            where = "; ".join(f"{assembly_label(t.for_part)} [{t.for_part}] attaches at {name(t.part)} connector {t.connector} "
                              f"({t.normal}-facing {t.type})" for t in self.next_targets[:6])
            lines.append("Next step adds: " + ", ".join(self.next_parts) + (f". {where}." if where else "."))
        errors = [i for i in self.issues if i.severity == "error"]
        if errors:
            lines.append("Model problems at this step: " + "; ".join(i.message for i in errors[:3]))
        return "\n".join(lines)


def _via(assembly: Assembly, joint_id: str, part: str) -> str:
    j = assembly.joints[joint_id]
    mine, theirs = (j.a, j.b) if j.a.part == part else (j.b, j.a)
    return f"{mine.connector} to {theirs.connector}"


def step_state(assembly: Assembly, step: int) -> StepState:
    if not 1 <= step <= len(assembly.steps):
        raise ValueError(f"the assembly has steps 1 to {len(assembly.steps)}, not {step}")
    sol = solve(assembly, step)
    s = assembly.step(step)
    added_in = assembly.step_of_instance()
    made_in = assembly.step_of_joint()
    made = assembly.joints_by(step)

    parts: List[PartState] = []
    for iid in assembly.added_by(step):
        if iid not in sol.poses:
            continue
        attached = []
        for jid in made:
            j = assembly.joints[jid]
            if iid in (j.a.part, j.b.part):
                other = j.b.part if j.a.part == iid else j.a.part
                attached.append({"part": other, "joint": jid, "via": _via(assembly, jid, iid)})
        parts.append(PartState(iid, assembly.instances[iid].part, assembly.label(iid), sol.poses[iid],
                               added_in[iid], added_in[iid] == step, attached))

    joints = []
    for jid in made:
        j = assembly.joints[jid]
        joints.append(JointState(jid, str(j.a), str(j.b), j.kind, made_in[jid], made_in[jid] == step,
                                 j.hardware, assembly.connector(j.a).type, assembly.connector(j.b).type))

    placements: List[Placement] = []
    for iid in s.adds:
        if iid not in sol.poses:
            continue
        parent = sol.tree.get(iid)
        if parent is None:      # the ground part
            continue
        pid, jid = parent
        j = assembly.joints[jid]
        end = j.a if j.a.part == pid else j.b
        contact = (sol.poses[pid] * assembly.connector(end).frame).p
        offset = v_sub(sol.poses[iid].p, sol.poses[pid].p)
        placements.append(Placement(iid, pid, jid, offset, relative_words(offset), contact, facing(sol.poses[iid])))

    next_parts: List[str] = []
    targets: List[Target] = []
    if step < len(assembly.steps):
        nxt = assembly.step(step + 1)
        next_parts = [assembly.label(i) for i in nxt.adds]
        present = set(sol.poses)
        for jid in nxt.joints:
            j = assembly.joints[jid]
            for here, there in ((j.a, j.b), (j.b, j.a)):
                if here.part in present and there.part not in present:
                    frame = sol.poses[here.part] * assembly.connector(here).frame
                    targets.append(Target(here.part, here.connector, assembly.connector(here).type, frame.p,
                                          direction_word(q_rotate(frame.q, (0, 0, 1))), there.part))

    return StepState(step, len(assembly.steps), s.title, s.instruction, s.expected_result, parts, joints,
                     placements, targets, next_parts, bounds(assembly, sol.poses), sol.issues, assembly.name,
                     {i: assembly.label(i) for i in (assembly.step(step + 1).adds if step < len(assembly.steps) else [])})


def step_states(assembly: Assembly) -> List[StepState]:
    return [step_state(assembly, s.index) for s in assembly.steps]


def describe_step(state: StepState) -> str:
    """A camera-checkable sentence for a step, used when no expected_result was written for it."""
    labels = {p.id: p.label for p in state.parts}
    bits = []
    for pl in state.placements:
        bits.append(f"{labels.get(pl.part, pl.part)} sits {pl.words} {labels.get(pl.relative_to, pl.relative_to)}"
                    f" with its top facing {pl.facing['top']}")
    if not bits and state.new_parts:
        bits = [f"{labels.get(p, p)} rests on the table" for p in state.new_parts]
    if not bits and state.new_joints:
        bits = [f"{len(state.new_joints)} more joint(s) are fastened"]
    return "; ".join(bits) + f". {len(state.parts)} part(s) are now assembled."


__all__ = ["StepState", "PartState", "JointState", "Placement", "Target", "step_state", "step_states",
           "describe_step", "direction_word", "relative_words", "facing"]
