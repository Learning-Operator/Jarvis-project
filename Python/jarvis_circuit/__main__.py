"""Command line for the circuit model.

    python -m jarvis_circuit check examples/circuits/blink_led.json            # problems + every step
    python -m jarvis_circuit check FILE --step 3                                # one step's reference
    python -m jarvis_circuit check FILE --json                                  # everything as JSON
    python -m jarvis_circuit layout FILE --out laid_out.json                    # fill in holes, wires, steps
    python -m jarvis_circuit plan FILE > plan.json          # what `python -m jarvis_loop.live --plan` follows
    python -m jarvis_circuit from-build examples/builds/led_breadboard.json     # old breadboard build spec
    python -m jarvis_circuit generate "make an LED blink with my Arduino" --out blink.json   # needs a model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import load_circuit
from .check import check_circuit
from .library import CircuitFormatError
from .plan import describe, to_task_instructions
from .state import step_state, step_states


def _write(data: dict, out: Optional[str]) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)
    else:
        print(text)


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")       # Ω on a Windows console
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="python -m jarvis_circuit", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check a circuit and print the state after each step")
    c.add_argument("file")
    c.add_argument("--step", type=int)
    c.add_argument("--json", action="store_true")
    lay = sub.add_parser("layout", help="write the circuit back with its breadboard layout and steps filled in")
    lay.add_argument("file")
    lay.add_argument("--out")
    p = sub.add_parser("plan", help="print the TaskInstructions plan the live loop follows")
    p.add_argument("file")
    p.add_argument("--out")
    b = sub.add_parser("from-build", help="convert a breadboard build spec (examples/builds) to a circuit")
    b.add_argument("file")
    b.add_argument("--out")
    g = sub.add_parser("generate", help="have a model design a circuit from a request")
    g.add_argument("prompt", nargs="+")
    g.add_argument("--out")
    g.add_argument("--retries", type=int, default=2)
    args = ap.parse_args(argv)

    try:
        if args.cmd == "from-build":
            from jarvis_vision.models import BuildSpec
            from .legacy import from_breadboard_build
            spec = BuildSpec.from_dict(json.loads(Path(args.file).read_text(encoding="utf-8")))
            _write(from_breadboard_build(spec).to_dict(), args.out)
            return 0
        if args.cmd == "generate":
            try:
                from dotenv import load_dotenv
                load_dotenv()
            except ImportError:
                pass
            from .generate import generate_circuit
            from .plan import default_backend
            result = generate_circuit(" ".join(args.prompt), default_backend(), max_retries=args.retries)
            if not result.fits:
                print(f"not a wiring project: {result.reason}", file=sys.stderr)
                return 2
            _write(result.circuit.to_dict(), args.out)
            print(result.report.summary(), file=sys.stderr)
            return 0 if result.report.ok else 1
        circuit = load_circuit(args.file)
    except (CircuitFormatError, ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "layout":
        _write(circuit.to_dict(), args.out)
        return 0
    if args.cmd == "plan":
        _write(to_task_instructions(circuit).to_dict(), args.out)
        return 0
    report = check_circuit(circuit)
    if args.json:
        print(json.dumps(describe(circuit), indent=2, ensure_ascii=False))
        return 0 if report.ok else 1
    states = [step_state(circuit, args.step, report)] if args.step else step_states(circuit, report)
    print(f"{circuit.name}: {len(circuit.components)} parts, {len(circuit.nets)} nets, "
          f"{len(circuit.layout.wires) if circuit.layout else 0} wires, {len(circuit.steps)} steps")
    print(report.summary())
    for s in states:
        print()
        print(f"== Step {s.step}: {s.title} ==")
        print(s.to_prompt_text())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
