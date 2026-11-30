"""Compare step judges on staged breadboard photos: latency, accuracy and token use.

    python -m jarvis_loop.bench PHOTO_DIR --judges ollama,openai,gemini [--crop] \
        [--price openai=0.15,0.60 --price gemini=0.30,2.50] [--runs 3] [--json out.json]

``board`` is also a judge name: the model-free board check (``fastcheck``), which needs the
``board`` corners and a ``before`` photo for each entry. Prices are what you pay per million input
and output tokens; nothing is assumed, so a judge without ``--price`` shows no cost.

PHOTO_DIR/labels.json (see docs/loop/README.md, "Fast corrections", for how to stage the photos):

    {"circuit": "examples/circuits/blink_led.json",      // or "plan": a TaskInstructions JSON file
     "board": {"corners": [[x, y], [x, y], [x, y], [x, y]], "image_size": [w, h]},   // optional
     "photos": [
        {"file": "02_r1_off_by_one.jpg", "before": "00_empty.jpg", "step": 1, "expected": "mistake",
         "holes": {"R1": {"1": "c1", "2": "c6"}}, "should_be": "c5", "note": "leg 2 one column right"}
     ]}

``expected`` is done | mistake | in_progress | unclear. ``holes`` (what is really on the board for this
step's items) and ``should_be`` (the hole the fix must name) are optional; when given, the board
check is also scored on reading the right holes and naming the right fix. Paths are relative to
PHOTO_DIR, except ``circuit``/``plan``, which may also be relative to the current directory.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

STATES = ("done", "mistake", "in_progress", "unclear")


@dataclass
class Entry:
    file: str
    step: int
    expected: str
    before: Optional[str] = None
    holes: Dict[str, Dict[str, str]] = field(default_factory=dict)
    should_be: Optional[str] = None
    note: str = ""


@dataclass
class Labels:
    root: Path
    plan: Any
    board: Optional[Dict[str, Any]]
    entries: List[Entry]


def load_labels(photo_dir: str) -> Labels:
    """Read PHOTO_DIR/labels.json. Raises ValueError with what is wrong."""
    from .plan import load_plan, usable

    root = Path(photo_dir)
    path = root / "labels.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from None

    def find(name: str) -> Path:
        for p in (root / name, Path(name)):
            if p.exists():
                return p
        raise ValueError(f"{name} not found (relative to {root} or the current folder)")

    if data.get("circuit"):
        from jarvis_circuit import load_circuit, to_task_instructions

        plan = usable(to_task_instructions(load_circuit(find(data["circuit"]))))
    elif data.get("plan"):
        plan = load_plan(str(find(data["plan"])))
    else:
        raise ValueError('labels.json needs "circuit" or "plan"')
    entries = []
    for i, raw in enumerate(data.get("photos") or []):
        try:
            e = Entry(file=str(raw["file"]), step=int(raw["step"]), expected=str(raw["expected"]).strip().lower(),
                      before=raw.get("before"), holes=dict(raw.get("holes") or {}), should_be=raw.get("should_be"),
                      note=str(raw.get("note") or ""))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f'photos[{i}] needs "file", "step" and "expected"') from None
        if e.expected not in STATES:
            raise ValueError(f"photos[{i}].expected must be one of {', '.join(STATES)}")
        if not (root / e.file).exists():
            raise ValueError(f"photos[{i}]: {root / e.file} does not exist")
        entries.append(e)
    if not entries:
        raise ValueError("labels.json has no photos")
    return Labels(root, plan, data.get("board"), entries)


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 1)


class BoardJudge:
    """The model-free board check as a bench judge: before photo -> photo -> verdict."""

    name = "board"

    def __init__(self, plan: Any, board: Dict[str, Any]) -> None:
        from .board import BoardGrid
        from .fastcheck import FastChecker

        self.checker = FastChecker.for_plan(plan, BoardGrid.from_dict(board))
        if self.checker is None:
            raise ValueError("the board judge needs a breadboard circuit plan")
        self.last_outcome: Any = None

    def judge_pair(self, before: Any, after: Any, step: int) -> Dict[str, Any]:
        from .change import ChangeDetector

        self.checker.detector = ChangeDetector(self.checker.grid)
        # earlier steps as planned: what is on the board before this photo is the step's start
        self.checker.known = {}
        self.checker.detector.update(before)
        out = self.last_outcome = self.checker.check(after, step)
        return {"state": out.decision or "unclear", "confidence": out.confidence, "seen": out.seen or out.reason,
                "problem": out.problem, "fix": (out.correction or {}).get("say")}


def _crop_of(labels: Labels, before: Any, after: Any) -> Any:
    from .board import BoardGrid
    from .change import ChangeDetector

    det = ChangeDetector(BoardGrid.from_dict(labels.board))
    det.update(before)
    return det.update(after).crop


def run_bench(labels: Labels, judges: Dict[str, Any], crop: bool = False, runs: int = 1,
              prices: Optional[Dict[str, Tuple[float, float]]] = None,
              clock: Any = time.perf_counter) -> Dict[str, Any]:
    """Every judge on every photo (``runs`` times). Returns the report as a dict."""
    from jarvis_vision.preprocess import load_image

    prices = prices or {}
    images = {}

    def image(name: str) -> Any:
        if name not in images:
            images[name] = load_image(str(labels.root / name))
        return images[name]

    report: Dict[str, Any] = {"photos": len(labels.entries), "runs": runs, "crop": crop, "judges": {}}
    for name, judge in judges.items():
        rows, latencies = [], []
        tokens_in = tokens_out = 0
        errors = 0
        for entry in labels.entries:
            for _ in range(runs):
                after = image(entry.file)
                before = image(entry.before) if entry.before else None
                t0 = clock()
                try:
                    if isinstance(judge, BoardJudge):
                        if before is None:
                            raise ValueError("the board judge needs a before photo")
                        verdict = judge.judge_pair(before, after, entry.step)
                    elif crop and before is not None and labels.board:
                        pic = _crop_of(labels, before, after)
                        verdict = (judge.judge(pic, labels.plan, entry.step, crop=True) if pic is not None
                                   else judge.judge(after, labels.plan, entry.step))
                    else:
                        verdict = judge.judge(after, labels.plan, entry.step)
                    error = None
                except Exception as exc:  # a failing judge is a result, not a crash
                    verdict, error = {"state": "error"}, f"{type(exc).__name__}: {exc}"
                    errors += 1
                ms = round((clock() - t0) * 1000, 1)
                latencies.append(ms)
                usage = dict(getattr(judge, "last_usage", None) or {}) if error is None else {}
                tokens_in += int(usage.get("input_tokens") or 0)
                tokens_out += int(usage.get("output_tokens") or 0)
                row = {"file": entry.file, "step": entry.step, "expected": entry.expected,
                       "got": verdict.get("state"), "ok": verdict.get("state") == entry.expected, "ms": ms,
                       "fix": verdict.get("fix"), "usage": usage}
                if error:
                    row["error"] = error
                if isinstance(judge, BoardJudge) and judge.last_outcome is not None and error is None:
                    out = judge.last_outcome
                    if entry.holes:
                        row["holes_ok"] = all(out.observed.get(k) == v for k, v in entry.holes.items())
                    if entry.should_be:
                        row["fix_ok"] = bool(out.correction and out.correction.get("should_be") == entry.should_be)
                rows.append(row)
        n = len(rows)
        summary: Dict[str, Any] = {
            "n": n, "accuracy": round(sum(r["ok"] for r in rows) / n, 3) if n else None,
            "p50_ms": percentile(latencies, 0.5), "p95_ms": percentile(latencies, 0.95), "errors": errors,
            "tokens_in": tokens_in, "tokens_out": tokens_out,
            "tokens_per_photo": round((tokens_in + tokens_out) / n, 1) if n else None,
        }
        for key in ("holes_ok", "fix_ok"):
            scored = [r[key] for r in rows if key in r]
            if scored:
                summary[key.replace("_ok", "_accuracy")] = round(sum(scored) / len(scored), 3)
        if name in prices:
            pin, pout = prices[name]
            summary["cost"] = round(tokens_in / 1e6 * pin + tokens_out / 1e6 * pout, 6)
            summary["cost_per_photo"] = round(summary["cost"] / n, 6) if n else None
        report["judges"][name] = {"summary": summary, "rows": rows}
    return report


def table(report: Dict[str, Any]) -> str:
    head = ["judge", "n", "accuracy", "p50 ms", "p95 ms", "errors", "tokens/photo", "cost", "holes ok", "fix ok"]
    lines = [head]
    for name, data in report["judges"].items():
        s = data["summary"]

        def fmt(v: Any) -> str:
            return "-" if v is None else str(v)

        lines.append([name, fmt(s["n"]), fmt(s["accuracy"]), fmt(s["p50_ms"]), fmt(s["p95_ms"]), fmt(s["errors"]),
                      fmt(s["tokens_per_photo"]), fmt(s.get("cost")), fmt(s.get("holes_accuracy")),
                      fmt(s.get("fix_accuracy"))])
    widths = [max(len(row[i]) for row in lines) for i in range(len(head))]
    out = ["  ".join(c.ljust(w) for c, w in zip(row, widths)) for row in lines]
    out.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(out)


def parse_prices(items: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    """["openai=0.15,0.60"] -> {"openai": (0.15, 0.60)} (per million input, output tokens)."""
    out = {}
    for item in items or []:
        try:
            name, value = item.split("=", 1)
            pin, pout = (float(v) for v in value.split(","))
        except ValueError:
            raise ValueError(f"--price {item!r}: use NAME=INPUT,OUTPUT (per million tokens)") from None
        out[name.strip()] = (pin, pout)
    return out


def make_judges(names: Sequence[str], labels: Labels, crop: bool) -> Dict[str, Any]:
    from .providers import make_step_judge

    judges = {}
    for name in names:
        if name == "board":
            if not labels.board:
                raise ValueError('the board judge needs "board" corners in labels.json')
            judges[name] = BoardJudge(labels.plan, labels.board)
        else:
            judges[name] = make_step_judge(provider=name, crop=crop)
    return judges


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Compare step judges on staged photos (see labels.json format in the docstring).")
    ap.add_argument("photo_dir")
    ap.add_argument("--judges", default="ollama", help="comma-separated: board, ollama, openai, gemini")
    ap.add_argument("--crop", action="store_true", help="judge the labelled crop of the change (needs board corners and before photos)")
    ap.add_argument("--runs", type=int, default=1, help="times to judge each photo")
    ap.add_argument("--price", action="append", default=[], help="NAME=INPUT,OUTPUT price per million tokens")
    ap.add_argument("--json", help="also write the full report here")
    args = ap.parse_args(argv)
    try:
        from .live import _load_env

        _load_env()
        labels = load_labels(args.photo_dir)
        prices = parse_prices(args.price)
        judges = make_judges([n.strip() for n in args.judges.split(",") if n.strip()], labels, args.crop)
    except (ValueError, RuntimeError) as exc:
        print(f"Could not start: {exc}", file=sys.stderr)
        return 2
    report = run_bench(labels, judges, crop=args.crop, runs=max(1, args.runs), prices=prices)
    print(table(report))
    summary = {name: data["summary"] for name, data in report["judges"].items()}
    print(json.dumps(summary, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Full report: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
