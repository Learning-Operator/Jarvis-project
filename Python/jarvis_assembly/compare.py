"""Check observed part poses against the reference graph state of a step.

Whatever estimates poses from the camera (point-cloud registration, a CAD-based pose model, an
LLM reading a photo) hands in ``{instance_id: Pose}`` in any world frame it likes. Only RELATIVE
poses across joints are compared, so moving or turning the whole build on the table changes nothing.
Turns after which a part looks the same (its symmetry) are not mistakes; revolute joints may spin.

    result = compare(assembly, step=3, observed={"bottom": Pose(...), "left_side": Pose(...)})
    result.status      # "correct" | "in_progress" | "incorrect"
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from .model import Assembly, tolerance_of
from .pose import Pose, v_norm, v_sub
from .solve import joint_error, solve
from .state import relative_words


@dataclass
class Finding:
    kind: str                   # missing_part | wrong_position | wrong_orientation | extra_part
    part: str
    message: str
    relative_to: Optional[str] = None
    position_error_mm: Optional[float] = None
    angle_error_deg: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in self.__dict__.items() if v is not None}


@dataclass
class Comparison:
    step: int
    status: str
    findings: List[Finding] = field(default_factory=list)
    pending: List[str] = field(default_factory=list)       # parts of this step not seen yet
    checked_joints: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {"step": self.step, "status": self.status, "findings": [f.to_dict() for f in self.findings],
                "pending": list(self.pending), "checked_joints": self.checked_joints}

    def summary(self) -> str:
        if self.status == "correct":
            return f"Step {self.step} matches the reference model ({self.checked_joints} joint(s) checked)."
        bits = [f.message for f in self.findings]
        if self.pending:
            bits.append("not placed yet: " + ", ".join(self.pending))
        return "; ".join(bits)


def compare(assembly: Assembly, step: int, observed: Mapping[str, Pose]) -> Comparison:
    sol = solve(assembly, step)
    expected = assembly.added_by(step)
    this_step = set(assembly.step(step).adds)
    added_in = assembly.step_of_instance()
    out = Comparison(step=step, status="correct")

    for iid in expected:
        if iid not in observed:
            if iid in this_step:
                out.pending.append(assembly.label(iid))
            else:
                out.findings.append(Finding("missing_part", iid,
                                            f"{assembly.label(iid)} from step {added_in[iid]} is missing"))
    for iid in observed:
        if iid not in assembly.instances:
            continue
        if iid not in expected:
            out.findings.append(Finding("extra_part", iid,
                                        f"{assembly.label(iid)} belongs to step {added_in[iid]}: you may be ahead"))

    for jid in assembly.joints_by(step):
        j = assembly.joints[jid]
        a, b = j.a.part, j.b.part
        if a not in observed or b not in observed or a not in sol.poses or b not in sol.poses:
            continue
        out.checked_joints += 1
        tol_mm, tol_deg = tolerance_of(assembly, j)
        exp_rel = sol.poses[a].inverse() * sol.poses[b]
        obs_a, obs_b = observed[a], observed[b]
        want_b = obs_a * exp_rel                       # where B should be, given where A really is
        mm = v_norm(v_sub(obs_b.p, want_b.p))
        if j.kind == "revolute":
            _, deg = joint_error(assembly, j, obs_a, obs_b)
        else:
            deg = assembly.definition_of(b).symmetry.angle_error(want_b.q, obs_b.q)
        if mm > tol_mm:
            delta = v_sub(obs_b.p, want_b.p)
            out.findings.append(Finding(
                "wrong_position", b,
                f"{assembly.label(b)} is {mm:.0f} mm off: it sits {relative_words(delta)} where it should be "
                f"on {assembly.label(a)}", a, mm, deg))
        elif deg > tol_deg:
            out.findings.append(Finding(
                "wrong_orientation", b,
                f"{assembly.label(b)} is turned {deg:.0f} degrees from how it should sit on {assembly.label(a)}",
                a, mm, deg))

    if out.findings:
        out.status = "incorrect"
    elif out.pending:
        out.status = "in_progress"
    return out


__all__ = ["Finding", "Comparison", "compare"]
