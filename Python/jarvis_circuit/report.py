"""Problems found in a circuit, in the same shape as the assembly graph's report."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Issue:
    severity: str            # "error" | "warning"
    code: str                # short_circuit, no_current_limit, wrong_connection, ...
    message: str
    step: Optional[int] = None
    subject: List[str] = field(default_factory=list)   # component ids / pins / net names it is about

    def key(self) -> tuple:
        return (self.code, tuple(sorted(self.subject)) or self.message)

    def to_dict(self) -> Dict[str, Any]:
        return {"severity": self.severity, "code": self.code, "message": self.message, "step": self.step,
                "subject": list(self.subject)}


@dataclass
class Report:
    issues: List[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    @property
    def errors(self) -> List[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> List[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    def add(self, issue: Issue) -> None:
        """Keep each problem once: the first time (step) it appears."""
        if all(i.key() != issue.key() for i in self.issues):
            self.issues.append(issue)

    def extend(self, issues: List[Issue]) -> None:
        for i in issues:
            self.add(i)

    def summary(self) -> str:
        if not self.issues:
            return "No problems found."
        lines = [f"{len(self.errors)} error(s), {len(self.warnings)} warning(s):"]
        for i in self.issues:
            at = f" (step {i.step})" if i.step else ""
            lines.append(f"- {i.severity} {i.code}{at}: {i.message}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "issues": [i.to_dict() for i in self.issues]}


__all__ = ["Issue", "Report"]
