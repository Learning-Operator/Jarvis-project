"""Evaluation harness for the verification layer.

Cases are JSON Lines. Each line:
  {"id": "...", "build": "path/to/build.json" (relative to the cases file),
   "step": 2, "scene": {...SceneState...},
   "label": {"status": "incorrect", "error_types": ["wrong_color"]}}

Run:  python -m jarvis_vision.eval examples/eval/cases.jsonl

Metrics that matter for this product:
  * false_alarm_rate - how often we call a fine build "incorrect" (annoys users)
  * catch_rate       - how often we catch a real mistake (the whole point)
  * status_accuracy  - overall agreement on the four statuses
  * error_type_match - for caught mistakes, did we name the right mistake(s)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import BuildSpec, SceneState
from .verifier import VerifierConfig, verify


def load_cases(path: Path) -> List[Dict[str, Any]]:
    cases = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            cases.append(json.loads(line))
    return cases


def evaluate(cases_path: Path, config: Optional[VerifierConfig] = None) -> Dict[str, Any]:
    cases_path = Path(cases_path)
    builds: Dict[str, BuildSpec] = {}
    rows = []
    for case in load_cases(cases_path):
        bpath = (cases_path.parent / case["build"]).resolve()
        if str(bpath) not in builds:
            builds[str(bpath)] = BuildSpec.from_dict(json.loads(bpath.read_text()))
        build = builds[str(bpath)]
        result = verify(SceneState.from_dict(case["scene"]), build, case["step"], config)
        rows.append((case, result))

    n = len(rows)
    status_ok = sum(1 for c, r in rows if r.status.value == c["label"]["status"])
    true_bad = [(c, r) for c, r in rows if c["label"]["status"] == "incorrect"]
    true_fine = [(c, r) for c, r in rows if c["label"]["status"] in ("correct", "in_progress")]
    caught = sum(1 for _, r in true_bad if r.status.value == "incorrect")
    false_alarms = sum(1 for _, r in true_fine if r.status.value == "incorrect")
    type_ok = sum(
        1
        for c, r in true_bad
        if r.status.value == "incorrect"
        and sorted(e.error_type.value for e in r.errors) == sorted(c["label"].get("error_types", []))
    )
    confusion = Counter((c["label"]["status"], r.status.value) for c, r in rows)
    return {
        "cases": n,
        "status_accuracy": status_ok / n if n else None,
        "catch_rate": caught / len(true_bad) if true_bad else None,
        "false_alarm_rate": false_alarms / len(true_fine) if true_fine else None,
        "error_type_match": type_ok / caught if caught else None,
        "confusion": {f"{a}->{b}": v for (a, b), v in sorted(confusion.items())},
        "failures": [
            {"id": c["id"], "expected": c["label"]["status"], "got": r.status.value}
            for c, r in rows
            if r.status.value != c["label"]["status"]
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m jarvis_vision.eval CASES.jsonl", file=sys.stderr)
        return 2
    print(json.dumps(evaluate(Path(argv[0])), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
