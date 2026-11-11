"""Compare models on the same prompts. This is how to pick the box-2 LLM with evidence.

    python3 -m jarvis_instructions.evaluate --model qwen3.5:9b --out results/qwen
    python3 -m jarvis_instructions.evaluate --model ministral-3:8b --out results/ministral

Each line of the prompts file is {"id", "prompt", "expect"} where expect is "plan"
(should produce steps) or "clarify" (should ask questions instead). The report counts
what a program can check: valid output, whether it needed retries, whether it chose
the right mode, step counts, and time. It cannot judge whether the steps are GOOD.
Read the saved outputs (--out) for that; it is the part that decides the winner.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .backends import BackendError, make_backend
from .generator import GenerationError, generate_instructions

DEFAULT_PROMPTS = Path(__file__).resolve().parent.parent / "examples" / "instructions" / "eval_prompts.jsonl"


def load_cases(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_cases(cases: List[Dict[str, Any]], backend: Any, out_dir: Optional[Path] = None,
              max_retries: int = 2) -> Dict[str, Any]:
    rows = []
    for case in cases:
        start = time.monotonic()
        row: Dict[str, Any] = {"id": case["id"], "expect": case["expect"], "valid": False,
                               "attempts": 0, "steps": 0, "right_mode": False, "error": None}
        try:
            plan = generate_instructions(case["prompt"], backend, max_retries=max_retries)
            row.update(valid=True, attempts=plan.meta["attempts"], steps=len(plan.steps),
                       right_mode=(plan.needs_clarification == (case["expect"] == "clarify")))
            if out_dir:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{case['id']}.json").write_text(json.dumps(plan.to_dict(), indent=2))
        except (GenerationError, BackendError, ValueError) as exc:
            row["error"] = str(exc)[:200]
        row["seconds"] = round(time.monotonic() - start, 2)
        rows.append(row)
    n = len(rows) or 1
    valid = [r for r in rows if r["valid"]]
    return {
        "model": getattr(backend, "name", "unknown"),
        "cases": len(rows),
        "valid_rate": len(valid) / n,
        "first_try_rate": sum(1 for r in valid if r["attempts"] == 1) / n,
        "right_mode_rate": sum(1 for r in rows if r["right_mode"]) / n,
        "avg_steps_on_plans": (sum(r["steps"] for r in valid if r["steps"]) /
                               max(1, sum(1 for r in valid if r["steps"]))),
        "avg_seconds": sum(r["seconds"] for r in rows) / n,
        "rows": rows,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate an LLM on the instruction-generation task.")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument("--out", type=Path, help="folder to save each generated plan for human review")
    args = ap.parse_args(argv)
    report = run_cases(load_cases(args.prompts), make_backend(model=args.model, base_url=args.base_url), args.out)
    print(f"model: {report['model']}   cases: {report['cases']}")
    print(f"valid output:        {report['valid_rate']:.0%}")
    print(f"valid on first try:  {report['first_try_rate']:.0%}")
    print(f"chose right mode:    {report['right_mode_rate']:.0%}  (plan vs ask-a-question)")
    print(f"avg steps per plan:  {report['avg_steps_on_plans']:.1f}")
    print(f"avg seconds/request: {report['avg_seconds']:.1f}")
    for r in report["rows"]:
        flag = "ok " if r["valid"] and r["right_mode"] else "BAD"
        print(f"  {flag} {r['id']:<22} attempts={r['attempts']} steps={r['steps']:<3} {r['seconds']}s {r['error'] or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
